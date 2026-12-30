<h1><a href="https://github.com/vaaleerkiin/Kyven"><img src="hosts/nuke/icons/kyven_logo.png" alt="Kyven Tools logo" width="48" align="middle"></a>&nbsp;Kyven Tools</h1>

**Local tools for Foundry Nuke. Track a shot, build a matte, remove an object or make a masked edit to an image or video.**

Kyven is in active pre-alpha and is developed primarily for Nuke on Windows. Inference runs locally.

## Start here

1. Download the ZIP or clone Kyven into a writable folder.
2. Add the `hosts/nuke` plugin path to `.nuke/init.py` and restart Nuke.
3. Choose the node for your shot and follow its setup. Model Manager installs the supported models and their dependencies.

[Windows installation](docs/INSTALLATION.md) · [Choose a tool](docs/NODES.md) · [Documentation website](https://vaaleerkiin.github.io/Kyven/)

## LTX video tools

Follow the same runner through 49 frames of an ActionVFX parking-lot chase. Each preview opens a different pass on the shot. [Masks and capture settings](docs/EXAMPLES.md#parking-lot-chase)

### LTX Alpha Gen

For several shots on disk, open `alpha-web.cmd` to [queue sequences from a local browser](docs/ALPHA_WEB.md). Each shot has its own input color space, frame range, crop, sampling settings and output version. The browser uses the same Kyven Server as Nuke.

<a href="docs/images/demos/ltx-pf0061/alpha.mp4"><img src="docs/images/demos/ltx-pf0061/alpha.jpg" alt="Play LTX Alpha Gen showing the source, matte and runner over a checkerboard"></a>

Generate a first roto pass from the RGB clip. A rough mask can guide the crop. Watch the gap between the runner’s legs and check the blurred hand before using the matte. [Play Alpha Gen](docs/images/demos/ltx-pf0061/alpha.mp4) · [Alpha Gen guide](docs/LTX_ALPHA.md)

### LTX Clean Plate

<a href="docs/images/demos/ltx-pf0061/clean-plate.mp4"><img src="docs/images/demos/ltx-pf0061/clean-plate.jpg" alt="Play LTX Clean Plate showing the runner, removal mask and rebuilt background"></a>

Connect the original clip to **Source**. Click **Process Current Frame** for a still or **Process Frame Range** for a full-frame background. **Native** keeps the original pixel grid and **Match Source Color** grades the result to the source. [Play the archived masked example](docs/images/demos/ltx-pf0061/clean-plate.mp4) · [Clean Plate guide](docs/LTX_CLEAN_PLATE.md)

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

The example uses HQ-SAM 2.1 Large with a subject ROI. Inspect the binary matte in **Alpha**.

[Segment guide: prompts, tracking and outputs](docs/SEGMENT.md)

### Refine — improve an existing matte's edges

**Use it for** hair, soft contours and partial transparency when a coarse mask
already identifies the subject. Source RGB supplies the edge detail; the trimap
marks known foreground, known background and the gray region to solve. Start
with a Segment, keyer or painted alpha.

![Refine before and after on a single frame](docs/images/demos/refine.gif)

[Watch MP4 · 2048 × 1080](docs/images/demos/refine.mp4)

[View the full reference board](docs/images/nodes/refine.png)

ViTMatte refines the silhouette around the head and sleeves. Inspect **Trimap** before processing fine edges.

[Refine guide: trimaps, tiling and alpha integration](docs/REFINE.md)

### Inpaint — paint out unwanted content

**Use it for** removing wires, small props, distracting objects or other marked
content when the surrounding image provides the background context. LaMa fills
the masked region without a text prompt. A tight crop with enough context is a
useful starting point for clean-up work.

![Inpaint before and after on a single frame](docs/images/demos/inpaint.gif)

[Watch MP4 · 1024 × 540](docs/images/demos/inpaint.mp4)

[View the full reference board](docs/images/nodes/inpaint.png)

Big-LaMa Native removes the person using a grown Segment matte. Inspect the reconstructed lines and texture along the bottom edge.

[Inpaint guide: models, masks and compositing](docs/INPAINT.md)

### Generative Fill — direct an edit with text

**Use it for** adding a prop, replacing an object, changing clothing or materials,
or removing content. The default [MOSS AnyPaint](docs/MOSS_FILL.md) uses the
separate **Mask** input. Connect Roto and select **Remove** to fill the area
without a prompt. For other operations describe the desired result. Mage and
FLUX also support **Full Frame** edits using Source alone.

![Generative-Fill before and after on a single frame](docs/images/demos/generative-fill.gif)

[Watch MP4 · 1024 × 540](docs/images/demos/generative-fill.mp4)

[View the full reference board](docs/images/nodes/generative-fill.png)

The example uses the same removal matte as Inpaint, with a prompt to rebuild the storefront and pavement.

[Generative Fill guide: prompts, masks and outputs](docs/GENERATIVE_FILL.md)


### WAFT SmartVector — generate motion for other nodes

**Use it for** estimating movement between adjacent frames. Choose **Motion
Vectors** for consumers such as **VectorBlur**, or **Smart Vectors** for
surface-following warps and projections with **VectorDistort**. WAFT produces
vector channels that downstream nodes use to follow the shot's motion.

![Rooftop motion and forward flow](docs/images/demos/waft.gif)

[Watch MP4 · 2304 × 864](docs/images/demos/waft.mp4)

[View the full reference board](docs/images/nodes/waft.png)

On an 8 px/frame camera pan, WAFT measures a median 8.01 px of horizontal motion. The example shows direction as hue and magnitude as brightness.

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

The wipe compares the same 3840 × 2160 frame before and after RTX reconstruction.

[DLSS guide: reconstruction, mask guides and temporal setup](docs/DLSS.md)

## Documentation

- [Nuke workflow](docs/NUKE.md) covers inputs, frame ranges, output and cache.
- [Control reference](docs/NODE_CONTROLS.md) lists factory values and menu choices.
- [Troubleshooting](docs/TROUBLESHOOTING.md) covers installation and processing errors.
- [Server API](docs/SERVER.md) covers local jobs and pipeline integration.
- [Third-party notices](THIRD_PARTY_NOTICES.md) records model, runtime and distribution terms.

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
