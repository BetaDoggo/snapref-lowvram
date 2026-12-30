"""The SnapRef Moss read inside ComfyUI's MOSS-Image model (wiring TA).

How it hooks in
- install(diffusion_model) replaces forward on every MOSS Block instance. The replacement looks at
  transformer_options: without this node's keys it calls the original forward with the same arguments, so the patch
  can stay on the model while it runs without a reference. Skip-layer guidance and other "dit" block replacements keep
  working: their original_block calls block(...), which lands here.
- Reader.wrapper is a DIFFUSION_MODEL wrapper on a clone of the model patcher. Per call it decides: nothing to read
  -> the stock call; otherwise it gets the references' keys and values (encoded once, see below), rotates the keys to
  the call's text length and hands the blocks a run context.
- In a read call only the positive rows read (cond_or_uncond = 0), and with fidelity below 1 the other rows read a
  scaled-down share. Every shared operation runs on the full batch exactly as in the stock block.

The read (TA): the block's own attention is the base model's, for every row. The reading rows' image queries, with
the drawing-side increment, run one more softmax over the reference keys alone; the result times lam (per layer and
head) is added before the output projection: o = W_o(native + r) + dW_o(r). At lam = 0 this is the base model.

Encoding: every reference goes alone through MOSSImage.preprocess_refs (t = 0, its own positions) with the
reading-side increments on and the adapter's role vector added to its time embedding. The keys and values of every
block are kept for the foreground tokens only.

Caches (shared, one entry each, see Store): the adapter's drawing side on the device and the references' K/V. They are
keyed by content, so a node that runs again with the same pictures encodes nothing. The K/V wait on the CPU between
runs, so the VAE has the VRAM. With low VRAM (Reader.streamed) they stay there during the run too, and each block's
share is copied when the block runs.

ComfyUI is imported only by ComfyOps (lazily); TorchOps is a pure-torch stand-in for the CPU tests."""
from __future__ import annotations

import contextlib
import hashlib
import logging
import time
import types
import uuid
import weakref
from typing import List, Optional, Sequence

import torch

from . import attn as A
from .lora import add_delta, fused_slice, stored_dtype

ENC_KEY = "snapref_moss_encode"
RUN_KEY = "snapref_moss_run"
WRAPPER_KEY = "snapref_moss"
WRAPPER_TYPE = "diffusion_model"          # comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
OUTER_TYPE = "outer_sample"               # comfy.patcher_extension.WrappersMP.OUTER_SAMPLE
# not passed on to the reference stream: this node's own keys, the batch layout of the sampled image, and block
# replacements (skip-layer guidance must not skip blocks while a reference is encoded)
_DROP_FOR_ENCODE = (RUN_KEY, ENC_KEY, "cond_or_uncond", "uuids", "optimized_attention_override", "patches_replace")
log = logging.getLogger("snapref_moss")


# ---------------------------------------------------------------------------------------------------------------------
# Block helper backends

class TorchOps:
    """Pure-torch stand-ins for the MOSS block helpers (fake blocks in the CPU tests): the inference branch of
    comfy/ldm/moss_image/model.py, including the in-place residual."""

    name = "torch"

    def modulate(self, x, norm, mod, i):
        return norm(x) * (1 + mod[i + 1]) + mod[i]

    def residual(self, x, y, mod, i):
        return x.addcmul_(y, mod[i])

    def _rope(self, x, pe):
        P = x.shape[-1] // 2
        a, b = x[..., :P].to(pe.dtype), x[..., P:].to(pe.dtype)
        return torch.cat([pe[..., 0, 0] * a + pe[..., 0, 1] * b, pe[..., 1, 0] * a + pe[..., 1, 1] * b], dim=-1).to(x.dtype)

    def norm_rope_q(self, block, q, pe):
        B, N, _ = q.shape
        return self._rope(block.q_norm(q.view(B, N, block.num_heads, -1)), pe)

    def attention(self, block, q, k, v, pe, transformer_options, ref_kv=None, kv_out=None, mask=None):
        B, N, _ = q.shape
        H = block.num_heads
        q = self._rope(block.q_norm(q.view(B, N, H, -1)), pe).flatten(2)
        k = self._rope(block.k_norm(k.view(B, N, H, -1)), pe).flatten(2)
        if kv_out is not None:
            kv_out[:, 0].copy_(k)
            kv_out[:, 1].copy_(v)
        if ref_kv is not None:
            k, v = torch.cat((k, ref_kv[:, 0]), dim=1), torch.cat((v, ref_kv[:, 1]), dim=1)
        out = torch.nn.functional.scaled_dot_product_attention(A.heads_split(q, H), A.heads_split(k, H), A.heads_split(v, H),
                                                               attn_mask=mask)
        return A.heads_merge(out)

    def situ(self, y):
        hidden, gate = y.chunk(2, dim=-1)
        return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))

    def linear_input_act(self, linear, y, act):
        return linear(self.situ(y))


class ComfyOps:
    """ComfyUI's own MOSS helpers (imported lazily): modulate, residual, attention, the fused RMSNorm + RoPE kernel of
    a query alone, and linear_input_act (int8 weights fold the activation into the input quantization)."""

    name = "comfy"

    def __init__(self):
        import comfy.ldm.moss_image.model as MM
        import comfy.model_management as mm
        import comfy.ops as cops
        import comfy.quant_ops as qops
        self.MM, self.mm, self.cops, self.ck = MM, mm, cops, getattr(qops, "ck", None)
        self.q_rope_kernel = hasattr(self.ck, "rms_rope_split_half1")
        self.q_rope_error = None

    def modulate(self, x, norm, mod, i):
        return self.MM.modulate(x, norm, mod, i, None)

    def residual(self, x, y, mod, i):
        return self.MM.residual(x, y, mod, i, None)

    def attention(self, block, q, k, v, pe, transformer_options, ref_kv=None, kv_out=None, mask=None):
        return self.MM.attention(q, k, v, block.q_norm, block.k_norm, pe, block.num_heads, block.comfy_attention,
                                 transformer_options, ref_kv, kv_out, mask)

    def norm_rope_q(self, block, q, pe):
        """RMSNorm + RoPE of a query alone -> (B, N, H, D): comfy_kitchen's fused kernel, or (a ComfyUI without it,
        a device it does not serve) the model's own differentiable path, which computes the same thing."""
        B, N, _ = q.shape
        q = q.view(B, N, block.num_heads, -1)
        if self.q_rope_kernel and not self.mm.in_training:
            scale, _, stream = self.cops.cast_bias_weight(block.q_norm, q, offloadable=True)
            try:
                return self.ck.rms_rope_split_half1(q, pe, scale, block.q_norm.eps)
            except (RuntimeError, AttributeError, TypeError, ValueError, AssertionError, NotImplementedError) as e:
                self.q_rope_kernel = False          # remembered: the fallback serves every later call
                self.q_rope_error = f"{type(e).__name__}: {e}"[:300]
                log.info("[SnapRef Moss] fused query kernel unavailable (%s); using the plain path", self.q_rope_error)
            finally:
                self.cops.uncast_bias_weight(block.q_norm, scale, None, stream)
        return self.MM.rope_split_half(block.q_norm(q), pe)

    def situ(self, y):
        f = getattr(self.cops, "INPUT_ACT_EAGER", {}).get("situ")
        if f is not None:
            return f(y)
        hidden, gate = y.chunk(2, dim=-1)
        return self.MM.situ(hidden, gate)

    def linear_input_act(self, linear, y, act):
        return self.cops.linear_input_act(linear, y, act)


# ---------------------------------------------------------------------------------------------------------------------
# Batch rows

class RowSel:
    """A set of batch rows with view access when they are contiguous."""

    def __init__(self, idx: Sequence[int], B: int):
        self.idx = [int(i) for i in idx]
        self.n, self.B = len(self.idx), B
        self.all = self.idx == list(range(B))
        contiguous = self.n > 0 and self.idx == list(range(self.idx[0], self.idx[0] + self.n))
        self.slice = slice(self.idx[0], self.idx[0] + self.n) if contiguous else None

    def take(self, t: torch.Tensor) -> torch.Tensor:
        if self.all:
            return t
        if self.slice is not None:
            return t[self.slice]
        return t.index_select(0, torch.tensor(self.idx, dtype=torch.long, device=t.device))

    @property
    def rows_arg(self):
        return None if self.all else (self.slice if self.slice is not None else self.idx)


def split_rows(cond_or_uncond: Sequence[int], B: int):
    """Batch rows of the positive (0) and the other entries; ComfyUI stacks equal chunks in cond_or_uncond order."""
    cu = list(cond_or_uncond)
    if not cu or B % len(cu):
        raise RuntimeError(f"SnapRef Moss: a batch of {B} does not split into the {len(cu)} cond/uncond parts ComfyUI "
                           "reports. Another custom node changed the batch on the way to the model.")
    per = B // len(cu)
    cond = [j * per + r for j, c in enumerate(cu) if c == 0 for r in range(per)]
    other = [j * per + r for j, c in enumerate(cu) if c != 0 for r in range(per)]
    return cond, other


# ---------------------------------------------------------------------------------------------------------------------
# The references' keys and values

class RefCache:
    """K/V of every block for the kept tokens of every reference, concatenated: kv (1, layers, 2, R, D).

    The keys were computed at f = 0 and are used at f = the call's text length (the geometry they were trained in), so
    they are rotated along the f axis. Only the f pairs of a head change. Their values at f = 0 are kept aside (an
    eighth of the K/V), and every rotation starts from them: however often the text length changes (a positive and a
    negative prompt of different lengths alternate at every step when fidelity is below 1), the keys are exactly what
    one rotation gives, with no rounding piling up in bf16."""

    def __init__(self, kv: torch.Tensor, sizes: Sequence[int], heads: int, axes_dim: Sequence[int], theta: float = 10000.0,
                 stream: bool = False):
        self.stream = stream          # kv stays on the CPU at f = 0; keys_values copies and rotates one block's share
        self.host = kv if stream else None      # the K/V at f = 0 on the CPU, once they have been there (park)
        self.kv, self.sizes = kv, [int(n) for n in sizes]
        self.heads, self.axes_dim, self.theta = int(heads), tuple(int(d) for d in axes_dim), float(theta)
        self.total = int(kv.shape[3])
        self.f_shift = 0.0
        head_dim = kv.shape[-1] // self.heads
        self.P = head_dim // 2
        omega, _ = A.pair_frequencies(self.axes_dim, self.theta)
        if omega.numel() != self.P:
            raise RuntimeError(f"SnapRef Moss: RoPE axes {self.axes_dim} give {omega.numel()} pairs, the model's heads have {self.P}")
        self.f_pairs = A.axis_pairs(self.axes_dim, 1)
        self.omega_f = omega[self.f_pairs]
        self._f0 = None          # (a, b): the f pairs' halves at f = 0, each (1, layers, R, heads, n_f)

    def _halves(self):
        k = self.kv[:, :, 0].unflatten(-1, (self.heads, 2 * self.P))            # a view: (1, layers, R, heads, head dim)
        fp = self.f_pairs
        return k[..., fp], k[..., self.P + fp.start:self.P + fp.stop]

    def rotate_to(self, f_shift: float) -> None:
        f_shift = float(f_shift)
        if f_shift == self.f_shift or self.total == 0:
            return
        if self.stream:
            self.f_shift = f_shift
            return
        a, b = self._halves()
        if self._f0 is None:
            if self.f_shift != 0.0:
                raise RuntimeError("SnapRef Moss: the reference keys lost their f = 0 values")
            self._f0 = (a.clone(), b.clone())
        a0, b0 = self._f0
        for i in range(self.kv.shape[1]):            # layer by layer: the float32 temporaries stay small
            ra, rb = A.rotate_pairs(a0[:, i], b0[:, i], f_shift, self.omega_f)
            a[:, i] = ra.to(a.dtype)
            b[:, i] = rb.to(b.dtype)
        self.f_shift = f_shift

    def keys_values(self, i: int, device=None, dtype=None):
        """The keys and values of block i, (1, R, D) each, in dtype. A streamed cache copies the block's share to the
        device here and rotates the copy, for every block that reads it."""
        k, v = self.kv[:, i, 0], self.kv[:, i, 1]
        if self.stream:
            k = k.to(device, non_blocking=True, copy=True)
            v = v.to(device, non_blocking=True)
            if self.f_shift != 0.0:
                heads = k.unflatten(-1, (self.heads, 2 * self.P))
                fp = self.f_pairs
                a, b = heads[..., fp], heads[..., self.P + fp.start:self.P + fp.stop]
                ra, rb = A.rotate_pairs(a, b, self.f_shift, self.omega_f)
                a.copy_(ra)
                b.copy_(rb)
        return (k, v) if dtype is None else (k.to(dtype), v.to(dtype))

    def park(self) -> bool:
        """Return False if the store must discard this entry to free VRAM."""
        if self.stream or self.kv.device.type != "cuda":
            return True
        if self.host is None:
            if not _ram_for(self.kv.numel() * self.kv.element_size()):
                return False
            try:
                host = _host_empty(self.kv.shape, self.kv.dtype)
            except (MemoryError, RuntimeError) as e:
                log.warning("[SnapRef Moss] Cannot allocate CPU reference cache: %s", e)
                return False
            if self._f0 is not None:      # back to f = 0
                for part, start in zip(self._halves(), self._f0):
                    part.copy_(start)
                self.f_shift = 0.0
            host.copy_(self.kv)
            self.host = host
        self.kv, self._f0, self.f_shift = self.host, None, 0.0
        return True

    def activate(self, device) -> None:
        if not self.stream and self.kv.device != device:
            self.kv = self.kv.to(device, non_blocking=True)

    @property
    def nbytes(self) -> int:
        n = self.kv.numel() * self.kv.element_size()
        if self._f0 is not None:
            n += sum(t.numel() * t.element_size() for t in self._f0)
        return n


def _ram_for(nbytes: int) -> bool:
    try:
        import psutil
        return psutil.virtual_memory().available > nbytes + 3 * 2 ** 30
    except ImportError:
        return True


def _host_empty(shape, dtype) -> torch.Tensor:
    """CPU memory for K/V: page-locked, which the GPU reads about twice as fast, where there is RAM to spare."""
    size = torch.empty((), dtype=dtype).element_size()
    for n in shape:
        size *= int(n)
    if torch.cuda.is_available() and _ram_for(size):
        try:
            return torch.empty(shape, dtype=dtype, pin_memory=True)
        except RuntimeError:
            pass
    return torch.empty(shape, dtype=dtype)


class Store:
    """The process-wide caches of this node: ONE set of reference K/V, keyed by its content. A second generation with
    the same pictures skips the encoding; other pictures replace the entry, so the memory used does not grow with the
    number of runs. release() also drops the adapters' CPU and device copies."""

    def __init__(self):
        self.key, self.cache = None, None
        self.encodes = 0
        self.busy = 0              # model calls of this node running now: the K/V they read can't be freed anyway
        self.pending = False       # a release asked for while busy, done when the call ends

    @contextlib.contextmanager
    def in_use(self):
        self.busy += 1
        try:
            yield
        finally:
            self.busy -= 1
            if self.busy == 0 and self.pending:
                self.pending = False
                self.release()

    def caches(self) -> tuple:
        return () if self.cache is None else self.cache if isinstance(self.cache, tuple) else (self.cache,)

    def park(self) -> None:
        for cache in self.caches():
            if not cache.park():
                # A character/style pair is one entry. Re-encode both next time.
                self.clear()
                break

    def on_device(self) -> bool:
        from . import adapter as AD
        return any(c.kv.device.type != "cpu" for c in self.caches()) or AD.any_on_device()

    def get(self, key):
        return self.cache if self.key == key else None

    def put(self, key, cache: RefCache) -> None:
        self.key, self.cache = key, cache

    def clear(self) -> None:
        self.key, self.cache = None, None

    def prepare_adapter(self, path: str) -> None:
        """Free the previous selection before decoding a new one. A legacy style and its base share the cache."""
        from . import adapter as AD
        if not self.busy and not AD.is_loaded(path):
            self.release()

    def release(self) -> None:
        from . import adapter as AD
        self.clear()
        AD.unload_all()


STORE = Store()


def key_mask_attention(block):
    """Comfy Kitchen's int8 attention when that is what the model's blocks run (--use-ck-attention, or marked in the
    checkpoint), else None: the read then uses the backend ComfyUI was told to use. It takes a bias per key at almost no
    cost; the others keep PyTorch's attention for the read, as upstream."""
    try:
        import comfy.ldm.modules.attention as attention
        int8 = attention.attention_comfy_kitchen_int8
        preferred = getattr(getattr(block, "comfy_attention", None), "function", None)
        return int8 if (preferred or attention.optimized_attention) is int8 else None
    except (ImportError, AttributeError):
        return None


def _model_dim(dm) -> int:
    emb = dm.video_embedder
    return int(getattr(emb, "out_features", None) or emb.weight.shape[0])


def _loaded_patcher(dm):
    import comfy.model_management as mm
    for loaded in mm.current_loaded_models:
        patcher = loaded.model
        if getattr(getattr(patcher, "model", None), "diffusion_model", None) is dm:
            return loaded, patcher
    return None, None


def make_room(dm, device, nbytes: int) -> None:
    """Ask ComfyUI to unload other models until nbytes fit on the device: its estimate for the sampled model, which
    stays, doesn't know about the K/V (upstream pull request 11)."""
    if nbytes <= 0 or torch.device(device).type == "cpu":
        return
    try:
        import comfy.model_management as mm
        if mm.get_free_memory(device) >= nbytes:
            return
        keep, _ = _loaded_patcher(dm)
        if keep is not None:
            mm.free_memory(nbytes, device, keep_loaded=[keep])
    except Exception as e:                 # no ComfyUI (tests) or another version: the allocation decides
        log.debug("[SnapRef Moss] make_room skipped: %s", e)


def model_token(dm) -> str:
    """Identity of a diffusion model object in cache keys (id() is reused after a model is unloaded)."""
    token = dm.__dict__.get("_snapref_moss_token")
    if token is None:
        token = uuid.uuid4().hex
        dm._snapref_moss_token = token
    return token


# ---------------------------------------------------------------------------------------------------------------------
# Block forward replacement

def install(dm) -> int:
    """Replace forward on every block of dm.layers (idempotent). Returns the number of blocks newly patched."""
    n = 0
    for i, block in enumerate(dm.layers):
        if block.__dict__.get("_srm_installed"):
            block._srm_index = i
            continue
        block._srm_prev = block.__dict__.get("forward")     # an earlier instance-level forward is chained, not lost
        block._srm_index = i
        block.forward = types.MethodType(_patched_forward, block)
        block._srm_installed = True
        n += 1
    return n


def uninstall(dm) -> int:
    n = 0
    for block in dm.layers:
        if not block.__dict__.get("_srm_installed"):
            continue
        prev = block.__dict__.get("_srm_prev")
        if prev is None:
            del block.forward
        else:
            block.forward = prev
        for a in ("_srm_prev", "_srm_index", "_srm_installed"):
            delattr(block, a)
        n += 1
    return n


def _stock(block, x, mod, pe, to, ref, ref_kv, kv_out, mask):
    prev = block.__dict__.get("_srm_prev")
    if prev is not None:
        return prev(x, mod, pe, to, ref, ref_kv, kv_out, mask)
    return type(block).forward(block, x, mod, pe, to, ref, ref_kv, kv_out, mask)


def _patched_forward(self, x, mod, pe, transformer_options={}, ref=None, ref_kv=None, kv_out=None, mask=None):
    to = transformer_options
    enc = to.get(ENC_KEY) if to else None
    if enc is not None:
        return _encode_forward(self, enc, x, mod, pe, to, ref, ref_kv, kv_out, mask)
    run = to.get(RUN_KEY) if to else None
    if run is None:
        return _stock(self, x, mod, pe, to, ref, ref_kv, kv_out, mask)
    rows = run.rows(x.shape[0], to)
    if rows is None:                       # this call carries no reading row (an uncond part split off on the way here)
        return _stock(self, x, mod, pe, to, ref, ref_kv, kv_out, mask)
    if ref is not None or ref_kv is not None or kv_out is not None:
        raise RuntimeError("SnapRef Moss cannot read in a call that also carries ComfyUI's own reference latents "
                           "(an edit / reference conditioning). Use one or the other.")
    return _read_forward(self, run, rows, x, mod, pe, to, mask)


def _project_qkv(block, y):
    if block.fused_qkv:
        return block.proj["qkv"](y).chunk(3, dim=-1)
    return block.proj["q"](y), block.proj["k"](y), block.proj["v"](y)


def _encode_forward(block, enc, x, mod, pe, to, ref, ref_kv, kv_out, mask):
    """A block while a reference is encoded: the reading-side increments on q, k, v, o, ffn_up_gate, ffn_down."""
    lo = enc.bank.layer(block._srm_index)
    if not lo:
        return _stock(block, x, mod, pe, to, ref, ref_kv, kv_out, mask)
    if ref is not None:
        raise RuntimeError("SnapRef Moss: unexpected in-sequence references while encoding a reference")
    ops = enc.ops
    y = ops.modulate(x, block.norm1, mod, 0)
    if block.fused_qkv:
        qkv = block.proj["qkv"](y)
        D = qkv.shape[-1] // 3
        for t in ("q", "k", "v"):
            qkv = add_delta(qkv, y, lo.get(t), feat=fused_slice(t, D))
        q, k, v = qkv.chunk(3, dim=-1)
    else:
        q = add_delta(block.proj["q"](y), y, lo.get("q"))
        k = add_delta(block.proj["k"](y), y, lo.get("k"))
        v = add_delta(block.proj["v"](y), y, lo.get("v"))
    del y
    out = ops.attention(block, q, k, v, pe, to, ref_kv, kv_out, mask)
    del q, k, v
    x = ops.residual(x, add_delta(block.proj["o"](out), out, lo.get("o")), mod, 2)
    del out
    y = ops.modulate(x, block.norm2, mod, 3)
    u = add_delta(block.proj["ffn_up_gate"](y), y, lo.get("ffn_up_gate"))
    del y
    act = ops.situ(u) if lo.get("ffn_down") is not None else None      # the activated input the down projection sees
    f = add_delta(ops.linear_input_act(block.proj["ffn_down"], u, "situ"), act, lo.get("ffn_down"))
    return ops.residual(x, f, mod, 5)


def _add_rows(out: torch.Tensor, r: torch.Tensor, rows: RowSel, tokens: slice) -> torch.Tensor:
    """out[rows, tokens] += r, r already selected (rows.n, len(tokens), D); in place on the fresh attention output."""
    r = r.to(out.dtype)
    if rows.all:
        out[:, tokens] += r
    elif rows.slice is not None:
        out[rows.slice, tokens] += r
    else:
        idx = torch.tensor(rows.idx, dtype=torch.long, device=out.device)
        sub = out.index_select(0, idx)
        sub[:, tokens] += r
        out.index_copy_(0, idx, sub)
    return out


def _read_refs(block, run, part, q, i, pe, row_scale) -> torch.Tensor:
    """One reader's softmax over its reference keys for the image queries q (n, HW, H*D), times lam and the row's share."""
    H = block.num_heads
    k, v = part.cache.keys_values(i, q.device, q.dtype)
    heads = [t.reshape(1, t.shape[1], H, -1).transpose(1, 2) for t in (k, v)]
    q = run.ops.norm_rope_q(block, q, pe).transpose(1, 2)
    scale = part.lam[i].expand(q.shape[0], -1)
    if row_scale is not None:                                             # the negative rows read a smaller share
        scale = scale * row_scale[:, None]
    return A.heads_merge(A.read_rows(q, *heads, scale, bias=part.bias, kernel=run.kernel))


def _read_forward(block, run, rows, x, mod, pe, to, mask):
    """A block in a read call: the base operations on the full batch, the TA read on the reading rows' image queries.
    mask (an additive bias on the text keys, e.g. a conditioning weight node) belongs to the block's own attention
    and is passed through; the read is a softmax over reference keys only and has no text key to bias."""
    C, row_scale = rows
    ops = run.ops
    i = block._srm_index
    HW = run.hw
    img = slice(0, HW)
    draw = run.draw.layer(i)

    y = ops.modulate(x, block.norm1, mod, 0)
    q, k, v = _project_qkv(block, y)
    # q~ = W_q h + dW_q h on the reading rows' image tokens, taken before anything normalizes q
    q_t = add_delta(C.take(q)[:, :HW].clone(), C.take(y)[:, :HW], draw.get("q"))
    if run.style is not None:
        style_draw = run.style.draw.layer(i)
        style_q = add_delta(C.take(q)[:, :HW].clone(), C.take(y)[:, :HW], style_draw.get("q"))
    del y
    out = ops.attention(block, q, k, v, pe, to, mask=mask)                # the base attention, every row
    del q, k, v
    r = _read_refs(block, run, run, q_t, i, pe[:, :HW], row_scale)
    # o = W_o(native + r) + dW_o(r) on the reading rows' image tokens, W_o(native) everywhere else
    out = _add_rows(out, r, C, img)
    if run.style is not None:
        # Independently normalized reads. Each bank's output delta acts only on its own read.
        sr = _read_refs(block, run, run.style, style_q, i, pe[:, :HW], row_scale)
        out = _add_rows(out, sr, C, img)
    o = block.proj["o"](out)
    o = add_delta(o, r, draw.get("o"), rows=C.rows_arg, tokens=img, x_selected=True)
    if run.style is not None:
        o = add_delta(o, sr, style_draw.get("o"), rows=C.rows_arg, tokens=img, x_selected=True)
    del out, r
    x = ops.residual(x, o, mod, 2)
    del o
    y = ops.modulate(x, block.norm2, mod, 3)
    y = block.proj["ffn_up_gate"](y)
    return ops.residual(x, ops.linear_input_act(block.proj["ffn_down"], y, "situ"), mod, 5)


# ---------------------------------------------------------------------------------------------------------------------
# One node run

class _Encode:
    __slots__ = ("bank", "ops")

    def __init__(self, bank, ops):
        self.bank, self.ops = bank, ops


class _Run:
    """What the blocks need in one model call. The reading rows are worked out from the batch a block actually
    receives and the cond_or_uncond it carries, not from what the wrapper saw: a wrapper further in may split or
    reorder the batch, and each part must still read (or not read) correctly."""

    __slots__ = ("ops", "cache", "draw", "lam", "bias", "hw", "uncond_scale", "_rows", "style", "kernel")

    def __init__(self, ops, cache, draw, lam, bias, hw, uncond_scale):
        self.ops, self.cache, self.draw, self.lam, self.bias, self.hw = ops, cache, draw, lam, bias, hw
        self.uncond_scale = uncond_scale
        self.style = None
        self.kernel = None
        self._rows = {}

    def rows(self, B: int, to):
        cu = tuple(to.get("cond_or_uncond") or (0,))
        key = (B, cu)
        if key not in self._rows:
            cond, other = split_rows(cu, B)
            scale = None
            if self.uncond_scale > 0.0 and other:        # every row reads, the others times uncond_scale
                scale = torch.ones(B, dtype=torch.float32)
                scale[other] = self.uncond_scale
                scale = scale.to(self.lam.device)
                cond = list(range(B))
            self._rows[key] = (RowSel(cond, B), scale) if cond else None
        return self._rows[key]


class Reference:
    """One prepared reference: its latent in model space (1, C, h, w) on the CPU, the indices of the tokens whose
    keys are read (None = all) and its weight against the other references."""

    __slots__ = ("latent", "keep", "weight", "note")

    def __init__(self, latent: torch.Tensor, keep: Optional[torch.Tensor] = None, weight: float = 1.0, note: str = ""):
        self.latent = latent.detach().to("cpu")
        self.keep = None if keep is None else torch.as_tensor(keep, dtype=torch.long).reshape(-1).cpu()
        self.weight, self.note = float(weight), note
        n = self.latent.shape[-2] * self.latent.shape[-1]
        if self.keep is not None and self.keep.numel() and (int(self.keep.min()) < 0 or int(self.keep.max()) >= n):
            raise ValueError(f"kept tokens outside 0..{n - 1}")

    @property
    def tokens(self) -> int:
        """the tokens whose keys are read"""
        return int(self.keep.numel()) if self.keep is not None else int(self.latent.shape[-2] * self.latent.shape[-1])

    def digest(self, h) -> None:
        t = self.latent.float().contiguous()
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
        h.update(b"all" if self.keep is None else self.keep.numpy().tobytes())


class Reader:
    """The references of one node, read through one adapter.

    strength scales lam (0 = the base model, 1 = as trained). uncond_scale: the rows that are not positive read too,
    their read times this factor (0 = as trained: only the positive rows read and CFG amplifies the whole reference
    effect; the node's fidelity is 1 - uncond_scale). Weights: a log bias per reference inside the one softmax, so
    they move the read between references and never change its total; equal weights are the trained read."""

    def __init__(self, adapter, refs: Sequence[Reference], strength: float = 1.0, uncond_scale: float = 0.0, ops=None,
                 base_model=None, style_reader=None):
        self.style_reader = style_reader
        self.adapter_path = adapter.path
        self.multi_only = getattr(adapter, "multi_only", False)
        self.character_only = getattr(adapter, "character_only", False)
        self.refs: List[Reference] = [r for r in refs if r.weight > 0.0]
        self.strength, self.uncond_scale = float(strength), min(1.0, max(0.0, float(uncond_scale)))
        self.ops = ops
        self._base = None if base_model is None else weakref.ref(base_model)
        h = hashlib.sha1()
        for r in self.refs:
            r.digest(h)
        self.digest = h.hexdigest()
        self._lam = None
        self.stats = {"calls": 0, "stock": 0, "read": 0, "encodes": 0, "encode_s": 0.0}

    @property
    def adapter(self):
        """The shared Adapter of the file this reader names. Looked up by path at every use, not held: ComfyUI keeps
        the output of a node (and so this reader) for as long as its inputs stay the same, and a reader that held
        its adapter would pin every adapter file ever tried in RAM. A file dropped from RAM is read again here."""
        from . import adapter as AD
        loaded = AD.load(self.adapter_path)
        if self.multi_only:
            return loaded.multi
        return loaded.character if self.character_only else loaded

    @property
    def active(self) -> bool:
        return bool(self.refs) and self.strength != 0.0

    def _get_ops(self):
        if self.ops is None:
            self.ops = _comfy_ops()
        return self.ops

    def _weights_uuid(self):
        """ComfyUI's id of the weight patches now loaded into the base model: a LoRA added after this node changes
        the model the reference is encoded with, so it must change the cache key too."""
        base = self._base() if self._base is not None else None
        return getattr(base, "current_weight_patches_uuid", None)

    def _lam_on(self, device) -> torch.Tensor:
        if self._lam is None or self._lam.device != device:
            lam = self.adapter.lam.to(device)
            self._lam = lam if self.strength == 1.0 else lam * self.strength
        return self._lam

    def _bias(self, cache: RefCache, like: torch.Tensor) -> Optional[torch.Tensor]:
        """The log weight of every reference key as an additive mask (1, 1, 1, R) in like's dtype, on its device."""
        import math
        ws = [r.weight for r, n in zip(self.refs, cache.sizes) if n > 0]
        if not ws or all(w == ws[0] for w in ws):
            return None
        return torch.cat([torch.full((n,), math.log(r.weight), dtype=torch.float32)
                          for r, n in zip(self.refs, cache.sizes) if n > 0]).to(like.device, like.dtype).reshape(1, 1, 1, -1)

    def kv_bytes(self, dm, device, dtype) -> int:
        """The keys and values of every kept token, as this node stores them."""
        tokens = sum(r.tokens for r in self.refs)
        return len(dm.layers) * 2 * _model_dim(dm) * tokens * torch.empty((), dtype=stored_dtype(device, dtype)).element_size()

    def streamed(self, dm, x) -> str:
        """What stays on the CPU, each block's share copied when it runs: "" nothing, "kv" the references' keys and
        values, "all" the adapter's matrices too.

        all: ComfyUI streams this model's weights to the device one module at a time (--novram, or a model too large for
        the device without dynamic VRAM). It marks that on the model (model_lowvram) when it loads it, and has then
        counted on nearly all of the device for the module that runs next.
        kv: dynamic VRAM, ComfyUI's default now. Weights move in and out as they run and nothing is marked, but what
        this node holds can't be moved out. So K/V that don't fit beside the model and take over a quarter of the
        device wait on the CPU."""
        try:
            import comfy.model_management as mm
        except ImportError:          # imported outside ComfyUI (tests, tools)
            return ""
        base = self._base() if self._base is not None else None
        if base is None:
            return "all" if mm.vram_state in (mm.VRAMState.LOW_VRAM, mm.VRAMState.NO_VRAM) else ""
        if getattr(base, "model_lowvram", False):
            return "all"
        _, patcher = _loaded_patcher(dm)
        if patcher is None or x.device.type != "cuda" or not getattr(patcher, "is_dynamic", bool)():
            return ""
        kv = sum(r.kv_bytes(dm, x.device, x.dtype) for r in (self, self.style_reader) if r is not None)
        total = mm.get_total_memory(x.device)
        fits = patcher.model_size() + patcher.memory_required(list(x.shape)) + kv <= total
        return "" if fits or kv <= total / 4 else "kv"

    def encode(self, dm, device, dtype, transformer_options=None, stream: str = "") -> RefCache:
        """The references' keys and values: on the device, or (stream) on the CPU. They are allocated once, and every
        reference is copied into its place as soon as it is encoded: at most one full encoding is held beside them."""
        read_bank = self.adapter.read_on(device, dtype, bool(stream))
        _draw, role = self.adapter.on(device, dtype, stream == "all")
        to = {k: v for k, v in (transformer_options or {}).items() if k not in _DROP_FOR_ENCODE}
        to[ENC_KEY] = _Encode(read_bank, self._get_ops())
        hook = None
        if role is not None:      # time_embedding(t = 0) + role, rounded as the training stream: out + role.to(out dtype)

            def add_role(module, args, out):
                return out + role.to(device=out.device, dtype=out.dtype)
            hook = dm.time_embedding.register_forward_hook(add_role)
        sizes = [r.tokens for r in self.refs]
        kv, start = None, 0
        try:
            from copy import copy
            step = self.adapter.meta.get("ref_rope_step", 0)
            if step not in (0, 1):
                raise ValueError("Unsupported reference RoPE step")
            for j, (r, n) in enumerate(zip(self.refs, sizes)):
                if n == 0:                   # nothing of it is read, and each one is encoded alone
                    continue
                encoder = dm
                if j and step:
                    # Match the multi_eval shifted reference axis without touching the shared model.
                    encoder = copy(dm)
                    shapes = [(1, 1)] * j + [tuple(r.latent.shape[-2:])]
                    pe = dm.rope(0, 0, 0, device, {}, shapes)[:, j:]
                    encoder.rope = lambda *args, _pe=pe, **kwargs: _pe
                part = encoder.preprocess_refs([r.latent.to(device=device, dtype=dtype)], to)     # (1, layers, 2, tokens, D)
                if kv is None:
                    shape = (*part.shape[:3], sum(sizes), part.shape[4])
                    store = stored_dtype(device, dtype)
                    if not stream and part.dtype == store and n == sum(sizes) and r.keep is None:
                        kv = part            # one whole reference: its own buffer
                        continue
                    kv = _host_empty(shape, store) if stream else torch.empty(shape, dtype=store, device=part.device)
                keep = None if r.keep is None else r.keep.to(part.device)
                for i in range(part.shape[1]):      # layer by layer: the temporaries stay small
                    for s in range(2):              # post-RoPE keys: dropping tokens after the encoding is exact
                        t = part[:, i, s] if keep is None else part[:, i, s].index_select(1, keep)
                        kv[:, i, s, start:start + n].copy_(t.to(kv.dtype))
                del part, t                  # t is a view: it would keep the whole buffer
                start += n
        finally:
            if hook is not None:
                hook.remove()
        if kv is None:                       # no reference kept a token
            kv = torch.empty((1, len(dm.layers), 2, 0, _model_dim(dm)), device=device, dtype=dtype)
        heads = dm.layers[0].num_heads
        axes = tuple(getattr(dm, "rope_axes_dim", None) or [kv.shape[-1] // heads // 4] * 4)
        if stream:
            log.info("[SnapRef Moss] %s: low VRAM: %sthe keys and values of %d reference(s) (%.0f MB) stay on the CPU, and "
                     "each block's share is copied when the block runs", self.adapter.name,
                     "the adapter's matrices and " if stream == "all" else "", len(self.refs),
                     kv.numel() * kv.element_size() / 2 ** 20)
        return RefCache(kv, sizes, heads, axes, stream=bool(stream))

    def _encode_room(self, dm, x, stream: str) -> None:
        """Room for ComfyUI's buffer for one reference and, unless streamed, for the K/V."""
        readers = [r for r in (self, self.style_reader) if r is not None]
        element = torch.empty((), dtype=x.dtype).element_size()
        one = max((r.latent.shape[-2] * r.latent.shape[-1] for reader in readers for r in reader.refs), default=0)
        need = len(dm.layers) * 2 * _model_dim(dm) * one * element
        if not stream:
            need += sum(r.kv_bytes(dm, x.device, x.dtype) for r in readers)
        make_room(dm, x.device, need)

    def cache_for(self, dm, x, transformer_options=None, stream: str = "") -> RefCache:
        if self.style_reader is not None:
            other = self.style_reader
            key = ("dual", self.adapter.token, self.digest, other.adapter.token, other.digest,
                   model_token(dm), self._weights_uuid(), str(x.device), x.dtype, stream)
            pair = STORE.get(key)
            if pair is None:
                STORE.clear()
                self._encode_room(dm, x, stream)
                pair = tuple(reader.encode(dm, x.device, x.dtype, transformer_options, stream)
                             for reader in (self, other))
                STORE.put(key, pair)
                STORE.encodes += 2
                self.stats["encodes"] += 2
            return pair
        key = (self.adapter.token, self.digest, model_token(dm), self._weights_uuid(), str(x.device), x.dtype, stream)
        cache = STORE.get(key)
        if cache is None:
            STORE.clear()                      # the old K/V go before the new ones are allocated
            from . import adapter as AD
            AD.release_all(except_token=self.adapter.token)
            self._encode_room(dm, x, stream)
            t0 = time.perf_counter()
            cache = self.encode(dm, x.device, x.dtype, transformer_options, stream)
            STORE.put(key, cache)
            STORE.encodes += 1
            self.stats["encodes"] += 1
            self.stats["encode_s"] += time.perf_counter() - t0
            log.info("[SnapRef Moss] %s: %d reference(s) encoded in %.2f s, %s keys, K/V %.0f MB%s", self.adapter.name,
                     len(self.refs), time.perf_counter() - t0, "+".join(str(n) for n in cache.sizes), cache.nbytes / 2 ** 20,
                     " on the CPU" if stream else "")
        return cache

    # -- ComfyUI hooks
    def outer(self, executor, *args, **kwargs):
        """ComfyUI can reuse a cached MODEL without running the node again."""
        from . import adapter as AD
        try:
            STORE.prepare_adapter((self.style_reader or self).adapter_path)
            return executor(*args, **kwargs)
        finally:
            AD.release_all()
            STORE.park()

    def wrapper(self, executor, x, timestep, context, transformer_options={}, **kwargs):
        st = self.stats
        st["calls"] += 1
        cu = list(transformer_options.get("cond_or_uncond") or [0])
        if not self.active or (0 not in cu and self.uncond_scale <= 0.0):
            st["stock"] += 1
            return executor(x, timestep, context, transformer_options, **kwargs)
        if kwargs.get("ref_kv") is not None or len(kwargs.get("ref_latents") or ()) > 0:
            raise RuntimeError("SnapRef Moss cannot read in a call that also carries ComfyUI's own reference latents "
                               "(an edit / reference conditioning). Use one or the other.")
        with STORE.in_use():
            return self._sample(executor, x, timestep, context, transformer_options, kwargs)

    def _sample(self, executor, x, timestep, context, transformer_options, kwargs):
        """One model call that reads the references."""
        st, dm = self.stats, executor.class_obj
        install(dm)
        stream = self.streamed(dm, x)
        cache = self.cache_for(dm, x, transformer_options, stream)
        for part in cache if isinstance(cache, tuple) else (cache,):
            part.activate(x.device)
        if self.style_reader is not None:
            cache, style_cache = cache
        if cache.total == 0:                   # no reference kept a key: nothing to read
            st["stock"] += 1
            return executor(x, timestep, context, transformer_options, **kwargs)
        cache.rotate_to(float(context.shape[1]))
        draw, _role = self.adapter.on(x.device, x.dtype, stream == "all")
        run = _Run(self._get_ops(), cache, draw, self._lam_on(x.device), self._bias(cache, x), x.shape[-2] * x.shape[-1],
                   self.uncond_scale)
        run.kernel = key_mask_attention(dm.layers[0])
        if self.style_reader is not None:
            other = self.style_reader
            style_cache.rotate_to(float(context.shape[1]))
            style_draw, _ = other.adapter.on(x.device, x.dtype, stream == "all")
            run.style = _Run(run.ops, style_cache, style_draw, other._lam_on(x.device),
                             other._bias(style_cache, x), run.hw, run.uncond_scale)
        run.rows(x.shape[0], transformer_options)      # its device tensors are made here, not inside a block
        st["read"] += 1
        to = dict(transformer_options)
        to[RUN_KEY] = run
        return executor(x, timestep, context, to, **kwargs)

    def patch(self, model_patcher):
        """A clone of a ComfyUI ModelPatcher that reads this reader's references. A SnapRef Moss reader already on the
        model is replaced: two of them would each read into the same blocks."""
        m = model_patcher.clone()
        if self._base is None:
            self._base = weakref.ref(m.model)
        install(m.model.diffusion_model)
        had = bool(m.wrappers.get(WRAPPER_TYPE, {}).get(WRAPPER_KEY))
        if had:
            m.remove_wrappers_with_key(WRAPPER_TYPE, WRAPPER_KEY)
            log.warning("[SnapRef Moss] the model already carried a SnapRef Moss node; this one replaces it. "
                        "Put several pictures into ONE node instead of chaining nodes.")
        m.add_wrapper_with_key(WRAPPER_TYPE, WRAPPER_KEY, self.wrapper)
        # outermost: a wrapper that calls the blocks itself without the executor would otherwise skip the read
        w = m.wrappers[WRAPPER_TYPE]
        m.wrappers[WRAPPER_TYPE] = {WRAPPER_KEY: w.pop(WRAPPER_KEY), **w}
        m.remove_wrappers_with_key(OUTER_TYPE, WRAPPER_KEY)
        m.add_wrapper_with_key(OUTER_TYPE, WRAPPER_KEY, self.outer)
        return m

    def direct_options(self, cond_or_uncond=(0,), extra: Optional[dict] = None) -> dict:
        """transformer_options for calling the diffusion model directly with this reader's wrapper (tests)."""
        to = dict(extra or {})
        to["wrappers"] = {WRAPPER_TYPE: {WRAPPER_KEY: [self.wrapper]}}
        to["cond_or_uncond"] = list(cond_or_uncond)
        return to


_OPS = None


def _comfy_ops():
    global _OPS
    if _OPS is None:
        _OPS = ComfyOps()
    return _OPS


# ---------------------------------------------------------------------------------------------------------------------
# Memory: follow ComfyUI's own unload

def _release_request(name: str, mm, a, k) -> None:
    if name == "unload_all_models":
        if STORE.busy:
            STORE.pending = True
        else:
            STORE.release()
    elif STORE.busy:
        return
    elif name == "soft_empty_cache":
        if k.get("force") or (a and a[0]):
            STORE.release()
    elif not k.get("for_dynamic") and STORE.on_device():
        from . import adapter as AD
        need = k.get("memory_required", a[0] if a else 0)
        device = k.get("device", a[1] if len(a) > 1 else None)
        if device is None or (torch.device(device).type != "cpu" and mm.get_free_memory(device) < need):
            STORE.park()
            AD.release_all()


def hook_memory_release() -> bool:
    """Empty this node's caches together with ComfyUI's unload_all_models (the Free model button, /free) and a forced
    soft_empty_cache, and take them off the device when free_memory needs the room. They live outside ComfyUI's
    accounting, so nothing else would ever free them. During this node's own model call they are in use: a forced
    soft_empty_cache (the attention's out-of-memory retry) then frees nothing, and unload_all_models waits for its end."""
    try:
        import comfy.model_management as mm
    except ImportError:
        return False
    for name in ("unload_all_models", "soft_empty_cache", "free_memory"):
        orig = getattr(mm, name, None)
        if orig is None or getattr(orig, "_snapref_moss_hooked", False):
            continue

        def wrapped(*a, _orig=orig, _name=name, **k):
            try:
                _release_request(_name, mm, a, k)
            except Exception as e:
                log.warning("[SnapRef Moss] memory hook (%s): %s", _name, e)
            return _orig(*a, **k)
        wrapped._snapref_moss_hooked = True
        setattr(mm, name, wrapped)
    return True
