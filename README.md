# SnapRef for ComfyUI Offloading fix

This repo contains fixed versions of the comfyui nodes from: [ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef) based on commit `9a4dbf2`

Previously snapref would load whatever weights it needed onto the gpu for the whole generation. For low vram systems this is very slow on Windows, and causes OOMs on Linux. This fix forces these weights off the gpu following the comfy offloading convention.

Do not copy this straight into your nodes folder, copy the folders individually like the upstream requires. I've kept it this way so that it might be easier to PR these changes later, when I find the time.

The [SwarmUI-SnapRef](https://github.com/BetaDoggo/SwarmUI-SnapRef) extension uses this modified version btw

