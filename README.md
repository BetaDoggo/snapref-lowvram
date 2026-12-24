# SnapRef Moss, low-VRAM build

**[SnapRef Moss](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4) for ComfyUI, changed in one way: it follows ComfyUI's VRAM
offloading.** With `--novram` or `--lowvram`, or a MOSS-Image model too large for the card, the upstream node runs out of memory
at the first step. This one runs.

This is the SnapRef Moss ComfyUI node from [ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef) (`comfyui_nodes/snapref_moss`,
version 4.0.1) with three files modified. The nodes, their inputs and the weights are the same, and while the model fits in VRAM
nothing behaves differently. SnapRef Moss is not mine: see [Credits and license](#credits-and-license).

## Why it runs out of memory

SnapRef Moss keeps two things on the GPU that ComfyUI's memory management doesn't know about: the adapter's matrices, and the keys
and values it reads from the reference pictures. The upstream node keeps both there for the whole run, which is right while the
model fits in VRAM.

When ComfyUI has to offload the model, it streams the model's weights to the GPU one module at a time and leaves nearly all of
the VRAM for the module that runs next. The node's share is still sitting there, so there isn't room, and generation stops with an
out-of-memory error inside the node. A GPU without bf16 makes it worse: ComfyUI computes in float32 there, which doubles both.

On a 6 GB card (RTX 2060, no bf16) with the int8 MOSS Image Base, started with `--novram`: with `Moss v4 FP8` in *Character &
Style*, the upstream node ran out of memory at the first step with about 5 GB held by the node. The same model without SnapRef
ran fine.

## What is different

When ComfyUI streams the model it marks that on the model (`model_lowvram`), and this node then streams the same way:

- **The adapter's matrices stay on the CPU.** Each block's share is copied to the GPU when the block runs, as ComfyUI does with
  the model's own weights.
- **The references' keys and values stay on the CPU too.** Each block's share is copied up when the block reads them. ComfyUI's
  own buffer of keys and values for a whole reference picture is moved to the CPU before the kept tokens are picked out of it.

When the model is loaded normally nothing changes: the same numbers and the same speed as upstream. ComfyUI's log says when the
node streams.

Two things to know:

- It is slower under offloading: every block copies its share from the CPU at every step.
- Encoding the references is still the high point, because ComfyUI's buffer for every token of a reference picture has to fit on
  the GPU while the picture is encoded: about 2 GB for 0.5 megapixels in float32, half that in bf16.

## Install

You need MOSS-Image in ComfyUI (0.43 or newer) and a SnapRef Moss adapter. Put the adapter's `.safetensors` in
`ComfyUI/models/snapref_moss/` (or in `models/loras/`), then:

```
git clone https://github.com/BetaDoggo/snapref-lowvram.git ComfyUI/custom_nodes/snapref-lowvram
```

Or in ComfyUI-Manager: *Install via Git URL*, `https://github.com/BetaDoggo/snapref-lowvram`.

**Keep only one copy of the SnapRef Moss node in `custom_nodes`.** If the upstream one is there as well, remove it and restart:
whichever copy loads first is used, and the other only writes a warning to the log. Both copies show up as *SnapRef Moss*.

## Use

As upstream: see the [model card](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4) and its
[example workflow](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4/resolve/main/workflows/snapref_moss_v4.json).

## What was tested

- ComfyUI 0.50.0 with `--novram`, RTX 2060 (6 GB), MOSS Image Base int8 (`moss_image_base_int8_convrot`), `snapref_moss_v4_fp8`,
  *Character & Style* with one reference, 1024×1024. The upstream node: out of memory at the first step. This build: the same
  generation succeeds, with a peak of 3.5 GB.
- Not tested under offloading: *Style*, *Separate characters* and *Mix*. They take the same path.
- The normal path is unchanged in the code, but this build has not been run on a card that holds the whole model, nor with the
  PRE1 adapter.
- Upstream was tested on ComfyUI 0.43.0 to 0.47.0; this change has only run on 0.50.0.

## Changes against upstream

The first commit here is upstream as published and the second is this change, so the diff between the two is all of it. Three
files in `core/`:

- `lora.py`: `Delta` and `Bank` take a `stream` flag. A streamed `Delta` keeps its matrices as stored and copies them to the
  tensor's device and dtype at each use.
- `adapter.py`: `Adapter.on(device, dtype, stream=False)`. With `stream` the banks hold nothing on the GPU, so one streamed copy
  serves every dtype; `device_bytes` is 0 for it.
- `runtime.py`: `Reader.streamed()` asks ComfyUI whether the model is streamed. `encode`, `cache_for` and `Adapter.on` take the
  flag, and `RefCache.keys_values(i, device)` copies a block's keys and values to the device when the cache is on the CPU.

Upstream's 4.1.0 (2026-12-23) adds independent character and style strengths. It changes no file in `core/`, so this change
applies to it unchanged; this repository is still 4.0.1, the version that was tested.

The same change is in the `comfy_node/snapref_moss` folder of the
[SwarmUI-SnapRef](https://github.com/BetaDoggo/SwarmUI-SnapRef) extension, which bundles this node for SwarmUI.

## Credits and license

SnapRef Moss, its weights and its ComfyUI node are by [0ppxnhximxr](https://huggingface.co/0ppxnhximxr), published in
[ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef) under the Apache License 2.0; `LICENSE` is theirs and unchanged. isnetis,
the background model the node can use, is [skytnt's anime-seg](https://huggingface.co/skytnt/anime-seg). This repository only
changes how the node uses VRAM.
