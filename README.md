# SnapRef and Refrain for ComfyUI Offloading fix

This repo contains fixed versions of the comfyui nodes from: [ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef) based on commit `9a4dbf2`, and a low VRAM loader for [ArcAnima/Refrain](https://github.com/ArcAnima/Refrain).

Previously snapref would load whatever weights it needed onto the gpu for the whole generation. For low vram systems this is very slow on Windows, and causes OOMs on Linux. This fix forces these weights off the gpu following the comfy offloading convention.

## SnapRef changes

- With ComfyUI's dynamic VRAM (the default now), the references' keys and values wait on the CPU when they don't fit next to the model. The first version of this fix didn't notice dynamic VRAM.
- Strength, Style Strength and Fidelity keep using the attention ComfyUI was started with, instead of falling back to PyTorch's. With `--use-ck-attention` on an RTX 2060, an 8 step 768x768 Anima image at Strength 0.7 went from 6.8 s to 4.9 s. The Sage Attention version of this is untested.
- SnapRef Moss uses less VRAM while reading the pictures and frees it after each run. Two pictures, or one in Character & Style, now run on a 6 GB card with the int8 MOSS Image and `Moss v4 FP8`.
- Anima-3.8B (52 blocks) is recognised. Only the block mapping was checked, not images.

## Refrain

Refrain's own nodes keep the whole model on the GPU in bf16. `refrain_lowvram` adds one node, **Refrain · Load (low VRAM)**, which on cards with less than 12 GB keeps the blocks that don't fit in RAM. On cards without bf16 (RTX 20 and older) it also runs the heavy parts in fp16, which is much faster there. With 12 GB or more it loads the model the way Refrain's own node does.

1. Install [Refrain's nodes](https://github.com/ArcAnima/Refrain) (`ComfyUI/custom_nodes/Refrain`). They're required, and not included here because of their non-commercial license. Tested with commit `4f3444b`.
2. Copy `comfyui_nodes/refrain_lowvram` into `custom_nodes`.
3. Put `Refrain-BF16.safetensors` in `checkpoints` or `diffusion_models`.
4. Use the node in place of **Refrain · Model**. It only gives the model, so load Anima's text encoder and VAE with ComfyUI's own nodes. For reference pictures, connect **Refrain · SnapRef** or **Refrain · Image Inputs** after it. **Refrain · References** only plugs into Refrain's own loader.

LoRAs for the 28 block Anima go between the loader and the picture nodes (untested so far). Don't use Anima-2.9B's: they end up on the wrong blocks without an error.

On an RTX 2060 (6 GB) with `--use-ck-attention`, 768x768, CFG 4.5, 2 passes:

| | Time per step | Peak VRAM |
|---|---|---|
| Text only | 1.9 s | 5.1 GB |
| One picture | 2.2 s | 5.0 GB |
| Two characters | 2.4 s | 5.3 GB |

These were measured with the same code in the SwarmUI extension. The FP8 file and cards with bf16 or 12 GB and more are untested.

## Installing

Do not copy this straight into your nodes folder, copy the folders individually like the upstream requires. I've kept it this way so that it might be easier to PR these changes later, when I find the time.

The [SwarmUI-SnapRef](https://github.com/BetaDoggo/SwarmUI-SnapRef) extension uses this modified version btw

The SnapRef nodes are Apache-2.0 like upstream. `refrain_lowvram` is GPL-3.0, see its `LICENSE`.

