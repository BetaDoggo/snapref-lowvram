# SnapRef for ComfyUI, low-VRAM build

**The two SnapRef ComfyUI nodes, changed in one way: they follow ComfyUI's VRAM offloading.** With `--novram` or `--lowvram`, or a
model too large for the card, the upstream nodes run out of memory while sampling. These run.

This is the `comfyui_nodes/` folder of [ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef) at commit `9a4dbf2`, with a low-VRAM
change in each node:

- `snapref`: the SnapRef node for Anima.
- `snapref_moss`: SnapRef Moss 4.1.0 for MOSS-Image ([model card](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4)).

The nodes, their inputs and the weights are the same as upstream's, and while the model fits in VRAM nothing behaves differently.
SnapRef is not mine: see [Credits and license](#credits-and-license).

## Layout

As in upstream's repository:

```
comfyui_nodes/
├── snapref/        SnapRef for Anima: SnapRef, SnapRef (Advanced), SnapRef (Mix)
└── snapref_moss/   SnapRef Moss 4.1.0 for MOSS-Image: SnapRef Moss, SnapRef Moss (Advanced), with its README and workflows
```

## Why they run out of memory

Both nodes keep two things on the GPU that ComfyUI's memory management doesn't know about: the adapter's matrices, and the keys and
values they read from the reference pictures (with Anima, about 0.9 GB per 1 megapixel reference). The upstream nodes keep both
there while sampling, which is right while the model fits in VRAM.

When ComfyUI has to offload the model, it streams the model's weights to the GPU one module at a time and leaves nearly all of
the VRAM for the module that runs next. The node's share is still sitting there, so there isn't room, and generation stops with an
out-of-memory error inside the node. A GPU without bf16 makes it worse for MOSS-Image: ComfyUI computes in float32 there, which
doubles both.

On a 6 GB card (RTX 2060, no bf16) with the int8 MOSS Image Base, started with `--novram`: with `Moss v4 FP8` in *Character &
Style*, the upstream node ran out of memory at the first step with about 5 GB held by the node. The same model without SnapRef
ran fine.

## What is different

When ComfyUI streams the model it marks that on the model (`model_lowvram`), and the nodes then stream the same way:

- **The adapter's matrices stay on the CPU.** Each block's share is copied to the GPU when the block runs, as ComfyUI does with
  the model's own weights.
- **The references' keys and values stay on the CPU too.** Each block's share is copied up when the block reads them.

The two nodes go about the second point differently, as their encoders differ. SnapRef Moss moves ComfyUI's buffer of keys and
values for a whole reference picture to the CPU before the kept tokens are picked out of it. SnapRef for Anima keeps the keys and
values itself, and moves each block's to the CPU as it is made.

When the model is loaded normally nothing changes: the same numbers and the same speed as upstream. ComfyUI's log says when a
node streams.

Two things to know:

- It is slower under offloading: every block copies its share from the CPU at every step.
- SnapRef Moss's first step is still the high point, because ComfyUI's buffer for every token of a reference picture has to fit on
  the GPU while the picture is encoded: about 2 GB for 0.5 megapixels in float32, half that in bf16.

## Install

As with upstream's repository: copy the folder of the node you need into `ComfyUI/custom_nodes/`.

```
git clone https://github.com/BetaDoggo/snapref-lowvram.git
cp -r snapref-lowvram/comfyui_nodes/snapref_moss ComfyUI/custom_nodes/    # SnapRef Moss, for MOSS-Image
cp -r snapref-lowvram/comfyui_nodes/snapref     ComfyUI/custom_nodes/    # SnapRef, for Anima
```

Check that `__init__.py` is directly inside the copied folder.

**Cloning this repository straight into `custom_nodes`, or installing it through ComfyUI-Manager's git URL, loads neither node:**
there is no `__init__.py` at its root, only the two node folders.

**Keep only one copy of each node in `custom_nodes`.** If upstream's is there as well, remove it and restart: whichever copy
loads first is used, and the other only writes a warning to the log. Both copies show up under the same names.

You also need:

- **SnapRef Moss:** MOSS-Image in ComfyUI (0.43 or newer), and a SnapRef Moss adapter (`.safetensors`) in
  `ComfyUI/models/snapref_moss/` or in `models/loras/`. See the node's [README](comfyui_nodes/snapref_moss/README.md).
- **SnapRef for Anima:** ComfyUI 0.29 or newer, an Anima model, and a SnapRef adapter in `models/loras/`. See
  [upstream's README](https://github.com/ArcAnima/SnapRef#readme).

## Use

As upstream. For SnapRef Moss, the node's folder has its README and three example workflows
(`comfyui_nodes/snapref_moss/workflows/`), and there is the [model card](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4).

## What was tested

All of it on ComfyUI 0.50.0 with `--novram`, RTX 2060 (6 GB), through the
[SwarmUI-SnapRef](https://github.com/BetaDoggo/SwarmUI-SnapRef) extension, which bundles the same files.

- **SnapRef Moss:** MOSS Image Base int8 (`moss_image_base_int8_convrot`), `snapref_moss_v4_fp8`, *Character & Style* with one
  reference, 1024×1024. The upstream node: out of memory at the first step. This build: the same generation succeeds, with a
  peak of 3.5 GB. That was on node 4.0.1; 4.1.0 changed no file the change is in.
- **SnapRef for Anima:** checked in SwarmUI on the same card, with the same files. Not recorded here: which of its modes and
  options that covered.
- Not tested under offloading: *Style*, *Separate characters* and *Mix* with SnapRef Moss. They take the same path.
- The normal path is unchanged in the code, but neither change has been run on a card that holds the whole model, nor with
  the PRE1 adapter.
- Upstream was tested on ComfyUI 0.43.0 to 0.47.0 (SnapRef Moss); these changes have only run on 0.50.0.

## Changes against upstream

**`comfyui_nodes/snapref_moss/core/`**, three files:

- `lora.py`: `Delta` and `Bank` take a `stream` flag. A streamed `Delta` keeps its matrices as stored and copies them to the
  tensor's device and dtype at each use.
- `adapter.py`: `Adapter.on(device, dtype, stream=False)`. With `stream` the banks hold nothing on the GPU, so one streamed copy
  serves every dtype; `device_bytes` is 0 for it.
- `runtime.py`: `Reader.streamed()` asks ComfyUI whether the model is streamed. `encode`, `cache_for` and `Adapter.on` take the
  flag, and `RefCache.keys_values(i, device)` copies a block's keys and values to the device when the cache is on the CPU.

**`comfyui_nodes/snapref/`**, two files:

- `__init__.py`: `_streaming()` asks ComfyUI whether the model is streamed. While it is, `_Adapter.cast` copies a LoRA's matrices
  to the GPU at each use instead of keeping a copy there, each block's keys and values go to the CPU as they are made, and
  `_block_kv` copies a block's share back when it is read.
- `mix.py`: the Mix engine's own cache path does the same.
- `__init__.py` also gives SnapRef (Advanced) two more references (`image_4`, `image_5`, `weight_4`, `weight_5`), as the
  SwarmUI-SnapRef extension bundles it. They do nothing when nothing is connected to them.

Every other file is upstream's, byte for byte. Upstream's tests and tools (`snapref_moss/tests`, `snapref_moss/tools`) are left
out.

The [SwarmUI-SnapRef](https://github.com/BetaDoggo/SwarmUI-SnapRef) extension bundles the same files, as `comfy_node/snapref` and
`comfy_node/snapref_moss`.

## Credits and license

SnapRef, its weights and its ComfyUI node are by [ArcAnima](https://github.com/ArcAnima/SnapRef). SnapRef Moss, its weights and
its ComfyUI node are by [0ppxnhximxr](https://huggingface.co/0ppxnhximxr), published in the same repository. Both are under the
Apache License 2.0; `LICENSE` is upstream's and unchanged. isnetis, the background model SnapRef Moss can use, is
[skytnt's anime-seg](https://huggingface.co/skytnt/anime-seg). This repository only changes how the nodes use VRAM, and gives
SnapRef (Advanced) two more reference inputs.
