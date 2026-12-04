# Kyven documentation

[Project overview](../README.md) · [Install](INSTALLATION.md) · [Nuke](NUKE.md) ·
[Troubleshooting](TROUBLESHOOTING.md)

For a first shot, follow [Installation](INSTALLATION.md), then use the table below to pick a node. The [visual guide](NODES.md) shows its input and result side by side. [Examples and settings](EXAMPLES.md) includes the source images and settings used for those comparisons.

## LTX video tools

[![Play the original shot, Alpha Gen matte, Clean Plate and three LTX Inpaint (Beta) edits](images/demos/ltx-pf0061/overview.jpg)](images/demos/ltx-pf0061/overview.mp4)

Use **LTX Alpha Gen** for a first roto pass, **LTX Clean Plate** to remove a masked object and **LTX Inpaint (Beta)** to preview a replacement or addition. [Play the six-panel comparison](images/demos/ltx-pf0061/overview.mp4) · [Install the LTX models](LTX_CLEAN_PLATE.md#model-manager)

## Choose a tool

| What you need | Start here | Check before processing the shot |
| --- | --- | --- |
| An object matte | [Segment](SEGMENT.md) | Place a positive point and inspect **Alpha** on one frame. Use SAM 2 tracking to follow the object through the shot. |
| A first roto pass from RGB video | [LTX Alpha Gen](LTX_ALPHA.md) | Play the matte in **Alpha** and inspect hands, hair and motion blur. |
| A clean background behind a masked object | [LTX Clean Plate](LTX_CLEAN_PLATE.md) | Use **LTX Clean Plate** for a single LTX frame. Try **Auto Remove** on a range that reveals the background. Include the object's shadow in the mask. |
| A preview of a replacement or addition | [LTX Inpaint (Beta)](LTX_INPAINT.md) | Mask the edit and describe the result. Inspect the shape and color after occlusions. |
| A soft edge from an existing matte | [Refine](REFINE.md) | Inspect **Trimap**. Gray should cover the uncertain edge. If Segment already supplies an Edge Guide, turn off **Generate Trimap from Mask**. |
| A clean plate | [Inpaint](INPAINT.md) | Supply the removal region in Mask alpha. Compare **Result** with Source along the boundary. |
| An edit described in words | [Generative Fill](GENERATIVE_FILL.md) | Enter the prompt and mask the permitted area. Generate one frame and inspect **Difference**. |
| Feature positions or a match-move | [Point Tracker](TRACKING.md) | Set a reference point, track through an occlusion and inspect where the feature reappears. |
| A corner pin or moving roto shape | [Planar Tracker](TRACKING.md) | Draw the surface on the reference frame and check the corners before exporting. |
| Motion channels from a plate | [WAFT SmartVector](WAFT.md) | Choose Motion Vectors or Smart Vectors for the downstream node. Include the vector channels in the EXR Write. |
| Reconstructed RGB on RTX | [DLSS](DLSS.md) | Compare **Result** with **Source** on one frame. For temporal processing, check the direction and units of the external vectors. |

## Guide map

| Guide | Audience | Read it for |
| --- | --- | --- |
| [Visual node guide](NODES.md) | Artist | Tool selection, inputs, first-frame settings and result channels |
| [Nuke control reference](NODE_CONTROLS.md) | Artist / TD | Captured control labels, factory values, choices and hover help |
| [Installation](INSTALLATION.md) | Artist / admin | First install, update, move, model installation |
| [Nuke workflow](NUKE.md) | Artist | Shared controls, ranges, outputs, cache, server behavior |
| [Examples and settings](EXAMPLES.md) | Artist | Source plates, output images and settings used in the comparisons |
| [Mage details](MAGE_FILL.md) | Artist / TD | Runtime setup, live color matching, edge controls and memory recovery |
| [WAFT development recovery](../development/waft/README.md) | Developer | Recreate dependencies, checkpoints and model builds from lightweight sources |
| [DLSS temporal research](DLSS_TEMPORAL.md) | Artist / TD | Native vector tools, finite history buffer, rejection and measured limits |
| [Models](MODELS.md) | Artist / TD | VRAM, model trade-offs, downloads, licenses |
| [Troubleshooting](TROUBLESHOOTING.md) | Everyone | Symptoms, checks, logs, recovery |
| [Server API](SERVER.md) | TD / developer | Endpoints, payload fields, queue and cache behavior |
| [Benchmarks](BENCHMARKS.md) | TD / developer | Measured performance and validation scope |

## Development

Start with the [project scope](../PROJECT_BIBLE.md) and [test guide](TESTING.md). The [model catalog decision](adr/0001-selectable-model-catalog.md) describes how providers are selected. The [WAFT architecture decision](adr/0008-standalone-waft.md) covers its standalone Nuke runtime. For documentation changes, see the [website build guide](WEBSITE.md).
