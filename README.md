<h1><a href="https://github.com/vaaleerkiin/Kyven"><img src="hosts/nuke/icons/kyven_logo.png" alt="Kyven Tools logo" width="48" align="middle"></a>&nbsp;Kyven Tools</h1>

**Local tools for Foundry Nuke. Track a shot, build a matte, remove an object or preview a masked video edit with LTX.**

[Website](https://vaaleerkiin.github.io/Kyven/) · [LTX video tools](#ltx-video-tools) · [More node examples](#real-examples) · [Install](#start-here) · [Documentation](docs/README.md)

**Status:** active pre-alpha, developed primarily for Nuke on Windows. Inference
stays on your workstation. The shared local server also runs optional
[LTX Alpha Gen](docs/LTX_ALPHA.md) for temporal mattes, [LTX Clean Plate](docs/LTX_CLEAN_PLATE.md) for background reconstruction and [LTX Inpaint (Beta)](docs/LTX_INPAINT.md) for prompted edits inside an alpha. Standalone WAFT runs through Nuke's native Inference nodes.

## LTX video tools

Follow the same runner through 49 frames of an ActionVFX parking-lot chase. Each preview opens a different pass on the shot. [Watch the full breakdown](docs/images/demos/ltx-pf0061/breakdown.mp4) · [Masks and capture settings](docs/EXAMPLES.md#parking-lot-chase)

### LTX Alpha Gen

<a href="docs/images/demos/ltx-pf0061/alpha.mp4"><img src="docs/images/demos/ltx-pf0061/alpha.jpg" alt="Play LTX Alpha Gen showing the source, matte and runner over a checkerboard"></a>

Generate a first roto pass from the RGB clip. A rough mask can guide the crop. Watch the gap between the runner’s legs and check the blurred hand before using the matte. [Play Alpha Gen](docs/images/demos/ltx-pf0061/alpha.mp4) · [Alpha Gen guide](docs/LTX_ALPHA.md)

### LTX Clean Plate

<a href="docs/images/demos/ltx-pf0061/clean-plate.mp4"><img src="docs/images/demos/ltx-pf0061/clean-plate.jpg" alt="Play LTX Clean Plate showing the runner, removal mask and rebuilt background"></a>

Mask the object and its shadow. For a single LTX frame, choose **LTX Clean Plate** and click **Process Current Frame**. For a range where the background becomes visible, **Auto Remove** can recover it from the other frames. The preview shows LTX recovering the curb and parking stripes. [Play Clean Plate](docs/images/demos/ltx-pf0061/clean-plate.mp4) · [Compare Auto Remove](docs/images/demos/ltx-pf0061/runner-auto.mp4) · [Clean Plate guide](docs/LTX_CLEAN_PLATE.md)

### LTX Inpaint (Beta)

<a href="docs/images/demos/ltx-pf0061/change.mp4"><img src="docs/images/demos/ltx-pf0061/change.jpg" alt="Play LTX Inpaint (Beta) changing a runner’s sweatshirt into a bright jacket"></a>

Mask the area and describe what should appear there. Use it to preview a change or addition. The jacket follows the runner, but the traffic cone’s reflective bands change width after an occlusion. [Change the jacket](docs/images/demos/ltx-pf0061/change.mp4) · [Add a cone](docs/images/demos/ltx-pf0061/add.mp4) · [Remove the runner](docs/images/demos/ltx-pf0061/remove.mp4) · [LTX Inpaint (Beta) guide](docs/LTX_INPAINT.md)

For installation, open **Model Manager…** from the LTX node. **INT8 ConvRot** is the tested default. **Manual Setup** shows each download and destination folder. [Install the LTX models](docs/LTX_CLEAN_PLATE.md#model-manager)

## Real examples

Watch the tracker and optical-flow examples in motion. The five image comparisons below sweep between input and result on a single frame. Drag the divider on the documentation site to inspect an edge. [Capture notes](docs/EXAMPLES.md)

### Segment — create an object matte

**Use it for** isolating a person, vehicle or prop for roto, selective grading,
compositing or an object-removal mask. Positive points identify the subject;
negative points exclude unwanted regions. SAM 2 tracking can propagate that
selection through a shot, with correction frames where needed.

![Segment before and after on a single frame](docs/images/demos/segment.gif)

[Watch MP4 · 2048 × 1080](docs/images/demos/segment.mp4)

[View the full reference board](docs/images/nodes/segment.png)

The 2K movie uses HQ-SAM 2.1 Large on the original plate with a subject ROI. In the separate reference board, five positive points select the person. The middle panel
shows the actual binary alpha; the right panel uses it to cut the person out of
Source. **Source + Alpha** keeps the original RGB visible and adds the matte in
alpha, so inspect **Alpha** or **Cutout** to judge the selection.

**Start:** connect Source, choose SAM 2.1 Small, place points and click **Process
Current Frame**. Use the alpha as your mask, or send it with original Source to
**Refine** when the edge needs soft coverage.

[Segment guide: prompts, tracking and outputs](docs/SEGMENT.md)

### Refine — improve an existing matte's edges

**Use it for** hair, soft contours and partial transparency when a coarse mask
already identifies the subject. Source RGB supplies the edge detail; the trimap
marks known foreground, known background and the gray region to solve. Start
with a Segment, keyer or painted alpha.

![Refine before and after on a single frame](docs/images/demos/refine.gif)

[Watch MP4 · 2048 × 1080](docs/images/demos/refine.mp4)

[View the full reference board](docs/images/nodes/refine.png)

The 2K movie shows ViTMatte Base refining the HQ-SAM silhouette. In the separate reference board, ViTMatte Small refines the Segment silhouette around the
person's head and sleeves. The same detail crop shows Source, the generated
trimap and the actual soft alpha. Settings are erosion 5 px, dilation 8 px and
512 px tiles. The result is an alpha matte for compositing.

**Start:** connect original Source and Mask alpha, inspect **Trimap**, then
**Process Current Frame**. **Source + Refined Alpha** carries the matte;
**Refined Cutout** applies it to RGB. If Segment supplies **Edge Guide**, turn
**Generate Trimap from Mask** off. Range frames are solved independently.

[Refine guide: trimaps, tiling and alpha integration](docs/REFINE.md)

### Inpaint — paint out unwanted content

**Use it for** removing wires, small props, distracting objects or other marked
content when the surrounding image provides the background context. LaMa fills
the masked region without a text prompt. A tight crop with enough context is a
useful starting point for clean-up work.

![Inpaint before and after on a single frame](docs/images/demos/inpaint.gif)

[Watch MP4 · 1024 × 540](docs/images/demos/inpaint.mp4)

[View the full reference board](docs/images/nodes/inpaint.png)

**In this example:** Big-LaMa Native removes the person using the Segment
silhouette grown by 14 px. It estimates the hidden shopfront and pavement.
The published result includes the remaining artifacts near the bottom edge;
inspect reconstructed lines and texture before accepting a repair.

**Start:** connect Source and a white removal Mask in alpha, check **Preview
Model Mask**, then **Process Current Frame**. Use **Result** for the clean-up
or **Generated Patch** for your own composite. Big-LaMa Native retains native
crop detail; LaMa ONNX Fast is the CPU/live-preview option. Each frame is
processed independently, so sequences can show texture variation.

[Inpaint guide: models, masks and compositing](docs/INPAINT.md)

### Generative Fill — direct an edit with text

**Use it for** adding a prop, replacing an object, changing clothing or materials,
or removing content with an explicit description of the intended replacement.
The prompt describes the edit; the alpha mask controls where RGB may change.
Mage is the factory default, with FLUX alternatives available.

![Generative-Fill before and after on a single frame](docs/images/demos/generative-fill.gif)

[Watch MP4 · 1024 × 540](docs/images/demos/generative-fill.mp4)

[View the full reference board](docs/images/nodes/generative-fill.png)

**In this example:** Mage receives the same removal mask as Inpaint and an
instruction to remove the man and restore the storefront and pavement. The
animated result uses a 768 px working side, four steps and seed 104. The reference board shows the earlier seed 42. Source pixels outside
the permission mask were verified unchanged. Compare the two removal examples
to see how their background estimates differ.

**Start:** connect Source and Mask alpha, enter Prompt, use **Install / Repair
Model** on first use, then **Generate Current Frame**. Keep **Grow / Erode 0** and **Mask Blur 0** for the original mask boundary. **Result** preserves Source alpha and other
channels; **Generated Patch** supports an external composite. Test a frame
before a range: a fixed seed does not provide temporal consistency.

After one generation, tune **Color Match Strength**, **Match Luminance**, **Match
Chroma**, **Grow / Erode** and **Mask Blur** live in Nuke. **Preview Blend Mask** shows
the final blend alpha. Result mask controls run after generation and leave the model mask unchanged. Processing Resolution is a dropdown up to **2048** for Mage.
Use a normal Write on the Group to save the adjusted look.

[Generative Fill guide: prompts, masks and outputs](docs/GENERATIVE_FILL.md) · [Mage setup](docs/MAGE_FILL.md)

### WAFT SmartVector — generate motion for other nodes

**Use it for** estimating movement between adjacent frames. Choose **Motion
Vectors** for consumers such as **VectorBlur**, or **Smart Vectors** for
surface-following warps and projections with **VectorDistort**. WAFT produces
vector channels that downstream nodes use to follow the shot's motion.

![Rooftop motion and forward flow](docs/images/demos/waft.gif)

[Watch MP4 · 2304 × 864](docs/images/demos/waft.mp4)

[View the full reference board](docs/images/nodes/waft.png)

**In this example:** Nuke pans the real photograph by 8 px per frame. Native
WAFT measures a median **8.01 px horizontal** displacement and approximately
zero vertical displacement. The final panel visualizes the actual forward flow:
hue encodes direction and brightness encodes magnitude. This controlled test
does not establish performance on moving subjects, deformation or occlusion.

**Start:** connect a sequence, choose Output Mode and render with an ordinary
**Write: EXR, channels = all**. Copy vector layers into a Source branch when a
downstream node needs both RGB and vectors. WAFT is a standalone Nuke 16 Cattery
plugin with embedded FP16/FP32 models; it needs no Kyven Server or Model Manager.
Its backward vectors can also feed DLSS after verifying direction, channels and
units for that shot.

[WAFT guide: output channels and downstream use](docs/WAFT.md) · [Standalone packaging](plugins/README.md)

### Point Tracker

![The vent in a fixed close-up as the pedestrian covers and reveals it.](docs/images/demos/rooftop-point.gif)

[Watch MP4 · 1024 × 360](docs/images/demos/rooftop-point.mp4)

Point Tracker follows individual features through a shot. Here the black square marks the rim of a blue roof vent. The pedestrian hides it on frames 34–49, so the square shows a predicted position. On frame 50 the vent is visible and the tracker measures it again.

Use the resulting tracks to attach a graphic, stabilize a patch for paint, or supply user tracks to Nuke’s CameraTracker. If a point slips, refine its trajectory or correct it by hand on the affected frame. [Point tracking workflow](docs/TRACKING.md)

### Planar Tracker

![The inspection grid follows the rooftop floor while shoes and a shadow cross it.](docs/images/demos/rooftop-planar.gif)

[Watch MP4 · 1152 × 576](docs/images/demos/rooftop-planar.mp4)

Planar Tracker follows a textured surface as its perspective changes. Here the black outline is the artist’s roof spline carried through the shot. The grid is a separate graphic driven by the exported CornerPin. A pedestrian matte keeps the moving foreground out of the solve.

Use the same solve to corner-pin a replacement screen, stabilize a sign for paint, or export the original spline as editable tracked Roto. [Planar tracking workflow](docs/TRACKING.md)

### DLSS — try neural RGB reconstruction on RTX

**Use it for** exploring neural changes to image detail and appearance on an RTX
system, then adjusting their contribution with **Intensity**. Use a mask guide
to focus processing and **Preserve Source Color** to retain Source RGB ratios.
Compare representative shot details before committing to a range.

![DLSS on the burning car composite, frame 570](docs/images/demos/dlss.gif)

[Watch MP4 · 3840 × 2160](docs/images/demos/dlss.mp4)

[Source](docs/images/examples/dlss-car-source.png) · [DLSS result](docs/images/examples/dlss-car-result.png)

The wipe shows the same burning-car frame before and after DLSS reconstruction. Both images are 3840 × 2160.

**Start:** install **Kyven DLSS Runtime**, connect Source and **Process Current
Frame**. For temporal correction across a shot, connect valid current-to-previous
Motion, check its channels and units, enable Temporal and process forward.
DLSS requires Windows and NVIDIA RTX; it has no CPU inference provider.

[DLSS guide: reconstruction, mask guides and temporal setup](docs/DLSS.md)

## Combine the tools

For roto, **Segment** selects the subject and **Refine** solves its soft edge.
Refine needs both the mask and the original RGB plate:

```text
Source ----------------------> Refine Source
Source -> Segment -----------> Refine Mask -> refined alpha for compositing
```

For clean-up, send the removal mask to **Inpaint**, or to **Generative Fill**
with a description of the desired edit. **WAFT** supplies motion data for vector
effects and can provide the external Motion required by temporal **DLSS**.
See the [visual workflow guide](docs/NODES.md) and
[Nuke control reference](docs/NODE_CONTROLS.md) for connections and output choices.

On video, use **Source + Alpha** from **LTX Alpha Gen** as a starting mask. Connect the original clip to **Source** on the next node. Send the matte to **Mask** on **LTX Clean Plate** to remove the subject, or on **LTX Inpaint (Beta)** to preview a replacement.

## Start here

| Tool | Included in the repository | Setup before first use |
| --- | --- | --- |
| [Segment](docs/SEGMENT.md) | SAM 2 segmentation and video tracking | Install a SAM 2 variant in Model Manager. |
| [Refine](docs/REFINE.md) | Trimap preparation and matting providers | Install a matting model such as ViTMatte Small. |
| [Inpaint](docs/INPAINT.md) | LaMa object-removal providers | Install a LaMa model such as LaMa ONNX Fast. |
| [Generative Fill](docs/GENERATIVE_FILL.md) | Mage and FLUX masked editing workers | Choose a model and click **Install / Repair Model**. Mage is the factory default. |
| [LTX Alpha Gen](docs/LTX_ALPHA.md), [Clean Plate](docs/LTX_CLEAN_PLATE.md) and [Inpaint (Beta)](docs/LTX_INPAINT.md) | Video matte, object removal and prompted edits | Open **Model Manager…** from the node. Choose a transformer and install, or use **Manual Setup** to verify weights you already have. |
| [Point Tracker](docs/TRACKING.md) | Point tracking, per-point refinement and native Nuke exports | Choose **Classical** for CPU tracking. For **AI Hybrid**, install BootsTAPIR or TAPNext++ through Model Manager. |
| [Planar Tracker](docs/TRACKING.md) | Surface tracking, corner corrections and warp exports | Choose **Classical** for a CPU solve. **AI Hybrid** uses the same optional tracking models as Point Tracker. |
| [WAFT SmartVector](docs/WAFT.md) | Cattery gizmo and two embedded models | Fetch the Git LFS models when cloning, or use the ZIP with models included. Connect the plugin path and restart Nuke 16. |
| [DLSS](docs/DLSS.md) | RTX reconstruction worker, shim and runtime metadata | On Windows with NVIDIA RTX, install **Kyven DLSS Runtime** in Model Manager. |

Full preview ZIP/wheel bundles can include the NVIDIA DLSS component locally.
They still use the managed runtime setup. WAFT remains an independent native
Nuke plugin with its models beside the gizmo.

**Download ZIP:** choose **Code > Download ZIP** and extract the archive. This
repository includes Git LFS models in GitHub archives, so both WAFT models arrive
inside the folder; Git and Git LFS are not required for ZIP installation.

**Clone with Git:** install Git LFS first, then run:

```bash
git lfs install
git clone https://github.com/vaaleerkiin/Kyven.git
```

For an existing clone, run `git lfs install` and `git lfs pull` from its root.
WAFT alone only needs the Nuke plugin path below; the server installer and model
selection are for the other Kyven tools.

1. Clone with Git LFS installed, or extract a complete Kyven bundle into its final
   writable folder. For an existing checkout, run `git lfs install` and `git lfs pull`
   to obtain the embedded WAFT models.
2. Add the plugin path to the user's `.nuke/init.py`:

```python
import nuke

nuke.pluginAddPath("D:/Kyven/hosts/nuke")
```

3. Restart Nuke and open **Nodes > Kyven > Model Manager**.
4. Select a model and **Install Selected**. The manager installs the base runtime,
   required components and model weights automatically. If no compatible Python
   is available, it downloads a private Python 3.12 into the Kyven folder.
   **Install Required Components** installs just the dependencies without downloading weights.
5. Create a node, choose **Cache Folder**, enter its **Name** and **Version**, then process.

`install.cmd` remains available for installation outside Nuke; choice **14** sets
up Mage Generative Fill without PyTorch or SAM. Choice **12** installs FLUX.
Both routes use the same trusted model catalog.

The installer is portable: it does not require administrator access, modify the registry, or install
system-wide Python packages. Read the [installation guide](docs/INSTALLATION.md) for requirements,
updates, moving the repository, and unattended model selection.

## Cache contract

The server-backed nodes share the Folder / Name / Version controls. Segment, Refine, Inpaint and Generative Fill write PNG results. DLSS and the three LTX nodes write EXRs. Standalone WAFT renders through a normal Nuke Write.

```text
<Cache Folder>/
└── <Name>/
    └── <Version>/
        ├── <Name>_<Version>.1001.png  (DLSS: .exr)
        ├── <Name>_<Version>.1002.png  (DLSS: .exr)
        └── _kyven_work/
```

The version root contains the public sequence. Sources, manifests, logits, trimaps, masks, and other
implementation files stay under `_kyven_work/`. Single frames and sequences share the same named output. In Segment, use SAM 2 tracking to process a sequence. Changing Cache Folder, Name, or Version reconnects a matching sequence.
DLSS uses the same Folder / Name / Version layout with float EXR output instead of PNG; see
the [DLSS cache guide](docs/DLSS.md#resolution-memory-and-cache).

## How it works

```text
Nuke Group node
      |
      | authenticated HTTP on 127.0.0.1
      v
Kyven Server -> single GPU job queue -> selected provider/model
      |
      v
Atomic artist cache -> ordinary Nuke Read
```

- Kyven's server adapters never import PyTorch or model packages. Standalone WAFT uses Nuke's built-in Inference runtime.
- The active provider remains resident between frames and jobs.
- Long operations are asynchronous, cancellable, and report progress.
- Cache manifests reject incomplete or mismatched results.
- Identical active requests share one server job instead of duplicating inference.

## Working with cached frames

In the Nuke nodes, choose **Frame Scope** (Current Frame by default) and click **Cache Frames** to prepare source inputs. Current-frame processing prepares missing inputs automatically; range processing prepares any missing frames before inference. After changing an upstream image, mask, or motion vector, use **Refresh Frames** for the affected scope and process again. Cached input snapshots and results are stored under the selected cache folder, name, and version. Hover over node controls for English explanations and adjustment guidance. See the [Nuke workflow](docs/NUKE.md) for details and existing-node upgrades.

## Privacy and licenses

Inference stays on the workstation. Kyven code is Apache-2.0; model entries are
pinned and checksum-verified. Mage uses an MIT worker; the optional FLUX/LanPaint
worker is separately GPL-3.0-licensed. The retired experimental MOSS Edit weights
have unconfirmed commercial terms. Review the
[third-party notices](THIRD_PARTY_NOTICES.md) for model, runtime and distribution terms.

## Documentation

Open the **[documentation home](docs/README.md)**. It provides reading paths for artists,
installation, troubleshooting, pipeline integration, and development.

Most-used guides:

- [Visual guide: inputs, settings and results for every node](docs/NODES.md)
- [Nuke control reference](docs/NODE_CONTROLS.md)
- [Nuke workflow](docs/NUKE.md)
- [Segment](docs/SEGMENT.md)
- [Refine](docs/REFINE.md)
- [LTX Alpha Gen](docs/LTX_ALPHA.md)
- [LTX Clean Plate](docs/LTX_CLEAN_PLATE.md)
- [LTX Inpaint (Beta)](docs/LTX_INPAINT.md)
- [Inpaint](docs/INPAINT.md)
- [Generative Fill](docs/GENERATIVE_FILL.md)
- [DLSS (optional RTX)](docs/DLSS.md)
- [WAFT SmartVector](docs/WAFT.md)
- [WAFT development recovery](development/waft/README.md)
- [Models and hardware](docs/MODELS.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)

## Repository map

```text
Kyven/
├── src/kyven/       host-neutral engine, providers, server, and CLI
├── hosts/nuke/      Nuke adapter and Group-node builders
├── plugins/Cattery/WAFT/  portable WAFT plugin with local embedded models
├── development/waft/     lightweight WAFT sources and recovery instructions
├── docs/            user and technical documentation
├── tests/           engine, server, and adapter tests
├── models/          locally installed weights; not committed
└── .runtime/        local server state and logs; not committed
```

Kyven is pre-alpha. Treat cached renders as working assets, while node layouts and provider APIs may
still change between revisions.
