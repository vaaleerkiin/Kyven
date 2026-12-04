# Choose a Kyven node

[Documentation home](README.md) · [Install](INSTALLATION.md) ·
[Shared Nuke workflow](NUKE.md) · [Control reference](NODE_CONTROLS.md)

Choose a node by the result you need. The comparisons below use a real
photographic plate and actual model results. Read the [capture notes](EXAMPLES.md)
for raw images, settings, display transforms and scope. Quality depends on the shot.

For temporal matting, background reconstruction and prompted changes on the same footage, watch the [LTX parking lot chase](EXAMPLES.md#parking-lot-chase).

For object removal, start with **LTX → Clean Plate → Auto Remove**. For a replacement or addition, use **LTX → Inpaint (Beta)** with a description of the result. The shot guide covers locked cameras, slight drift, visible background, moving surfaces and hidden lettering. [Choose a method for the shot](LTX_CLEAN_PLATE.md#choose-a-method-for-the-shot)

| I need… | Node | What comes out | Sequence behavior |
| --- | --- | --- | --- |
| A mask of an object | [Segment](#segment) | Binary alpha or three-state Edge Guide | SAM 2 tracking |
| A first-pass matte from RGB video | [LTX Alpha Gen](LTX_ALPHA.md) | Soft alpha at source size | Uses neighboring frames |
| A background behind a moving object | [LTX Clean Plate](LTX_CLEAN_PLATE.md) | Reconstructed RGB inside the removal mask | Can recover detail visible in other frames |
| A preview of a masked replacement | [LTX Inpaint (Beta)](LTX_INPAINT.md) | Prompted RGB inside the mask | Uses neighboring frames. Shape and detail can drift. |
| A better soft edge on an existing mask | [Refine](#refine) | Soft refined alpha | Independent frames |
| To remove an object without a prompt | [Inpaint](#inpaint) | Reconstructed RGB | Independent frames |
| To add, replace, change or remove content using text | [Generative Fill](#generative-fill) | Generated RGB within the result permission mask | Independent frames |
| Motion data between adjacent frames | [WAFT SmartVector](#waft-smartvector) | Vector channels | Adjacent-frame optical flow |
| Follow individual features through a shot | [Point Tracker](TRACKING.md) | Tracker, Transform or camera user tracks | Per-point solve, refinement and manual corrections |
| Match a flat surface or move a drawn contour | [Planar Tracker](TRACKING.md) | Tracked Roto, CornerPin, Transform, Tracker or STMap | Surface motion from a reference spline |
| Optional neural RGB reconstruction on RTX | [DLSS](#dlss) | Reconstructed RGB, original alpha/AOVs | Optional temporal history with external motion |

## LTX Alpha Gen

[![Play the source, predicted alpha and cutout of the moving runner](images/demos/ltx-pf0061/alpha.jpg)](images/demos/ltx-pf0061/alpha.mp4)

Connect RGB video to **Source**. Use **Source + Alpha** to pass the generated matte downstream. Inspect fast hands and motion blur on playback. [Play the matte](images/demos/ltx-pf0061/alpha.mp4) · [Alpha Gen guide](LTX_ALPHA.md) · [Controls](NODE_CONTROLS.md#ltx-alpha-gen)

## LTX Clean Plate

[![Play the runner, removal mask and rebuilt background](images/demos/ltx-pf0061/clean-plate.jpg)](images/demos/ltx-pf0061/clean-plate.mp4)

Connect the plate to **Source** and mask the object, shadow and reflections you want to remove. For one frame, choose **LTX Clean Plate** and click **Process Current Frame**. **Auto Remove** uses LaMa on one frame and can recover visible background across a range. [Play the removal](images/demos/ltx-pf0061/clean-plate.mp4) · [Clean Plate guide](LTX_CLEAN_PLATE.md) · [Controls](NODE_CONTROLS.md#ltx-clean-plate)

## LTX Inpaint (Beta)

[![Play the LTX Inpaint (Beta) wardrobe change](images/demos/ltx-pf0061/change.jpg)](images/demos/ltx-pf0061/change.mp4)

Mask the edit and describe the result. Inspect the whole shot for changes in shape and texture after an occlusion. [Play the wardrobe edit](images/demos/ltx-pf0061/change.mp4) · [LTX Inpaint (Beta) guide](LTX_INPAINT.md) · [Controls](NODE_CONTROLS.md#ltx-inpaint-beta)

## Segment

![Segment before and after on a single frame](images/demos/segment.gif)

[Watch MP4 · 2048 × 1080](images/demos/segment.mp4)

[View the full reference board](images/nodes/segment.png)

**Connect:** original Source to the single input. Put a positive Viewer point
inside the subject; enable negative points to reject unwanted regions.

**First frame:** install SAM 2.1 Small (Tiny for the 4 GB profile), choose Cache
Folder / Roto Name / Version, then **Process Current Frame**. Select **Alpha** to
judge the silhouette. **Source + Alpha** keeps Source RGB, so unchanged-looking
RGB in the Viewer does not mean segmentation failed.

**Result:** white alpha selects the object, black rejects background. **Cutout**
multiplies RGB by alpha. **Edge Guide** is confidence guidance for Refine, not a
solved soft matte.

**For a shot:** set a key, add correction frames, then run Forward / Backward /
Both Directions. One Segment node tracks one object.

[Full guide](SEGMENT.md) · [Controls](NODE_CONTROLS.md#segment)

## Refine

![Refine before and after on a single frame](images/demos/refine.gif)

[Watch MP4 · 2048 × 1080](images/demos/refine.mp4)

[View the full reference board](images/nodes/refine.png)

**Connect:** original Source to **input 1, Source** (left), coarse alpha or trimap
to **input 0, Mask** (right). Source RGB supplies the edge detail.

**First frame:** keep **Generate Trimap from Mask** on for a coarse mask. Inspect
**Trimap** and adjust **Foreground Erosion** / **Background Dilation**. Gray marks
the unknown region. Process, then inspect **Refined Matte** or **Source + Refined
Alpha**. Start with ViTMatte Small; reduce Tile Size if memory is insufficient.

**Result:** soft alpha for partial coverage. The mask must already identify the
subject. When Segment supplies **Edge Guide**, turn **Generate Trimap from Mask**
off. **Show Tiles** previews a processing plan, not a model result.

**For a shot:** each frame is independent. Optional Manual ROI alpha integration
affects the Group output; save it with a normal Write. **Create Matte Read** opens
the cached model matte before that integration.

[Full guide, tiles and integration](REFINE.md) · [Controls](NODE_CONTROLS.md#refine)

## Inpaint

![Inpaint before and after on a single frame](images/demos/inpaint.gif)

[Watch MP4 · 1024 × 540](images/demos/inpaint.mp4)

[View the full reference board](images/nodes/inpaint.png)

**Connect:** Source to **input 1, Source** and removal alpha to **input 0, Mask**.
White marks pixels to replace. Copy an RGB-only mask into alpha upstream.

**First frame:** choose a model, Cache Folder / Inpaint Name / Version. Check
Threshold, Invert and Model Mask Grow with **Preview Model Mask**, turn preview
off, then **Process Current Frame**. Auto crop includes surrounding context.
The factory model is Big-LaMa Native; LaMa ONNX Fast is the CPU/live-preview option.

**Result:** estimated replacement background, without a text prompt. Hidden plate
detail is reconstructed, not recovered exactly. **Result** has opaque alpha;
**Result + Mask Alpha** and **Generated Patch** support compositing.
**Difference** reveals changed RGB. Mask preprocessing affects both the model
region and composite; see the guide before disabling it.

**For a shot:** texture can flicker or swim because frames are independent.
Big-LaMa **Refined** is slower feature optimization, not temporal stabilization.

[Full guide and masks](INPAINT.md) · [Controls](NODE_CONTROLS.md#inpaint)

## Generative Fill

![Generative-Fill before and after on a single frame](images/demos/generative-fill.gif)

[Watch MP4 · 1024 × 540](images/demos/generative-fill.mp4)

[View the full reference board](images/nodes/generative-fill.png)

**Connect:** Source to **input 1, Source**, edit alpha to **input 0, Mask**. Enter
an instruction such as “Add a blue ceramic vase” or “Remove the vase and continue
the wall and floor.” Russian prompts are translated locally.

**First frame:** Mage-Flow Edit Turbo Q6 is the factory default. **Install / Repair
Model** prepares the selected backend. Start at **Processing Resolution 512**,
set Cache Folder / Fill Name / Version, then **Generate Current Frame**.
Live generation is hidden and off.

**Result:** edited RGB with Source alpha and other channels in **Result**.
Mage's separate result mask block applies signed **Grow / Erode** then ordinary
**Mask Blur**, both 0 by default. These controls update the cached composite;
Preview Model Mask and the mask sent to Mage remain unchanged. Preview Blend Mask
shows the final compositing alpha, limited to the generated crop.

**For a shot:** a fixed seed does not provide temporal consistency. Inspect
geometry and edges. Color Match corrects color/exposure, not wrong structure.
Edited RGB uses an 8-bit sRGB cache; protected live Source retains Nuke precision.

[Full guide](GENERATIVE_FILL.md) · [Mage details](MAGE_FILL.md) ·
[Controls](NODE_CONTROLS.md#generative-fill--mage)

## WAFT SmartVector

![Rooftop motion and forward flow](images/demos/waft.gif)

[Watch MP4 · 2304 × 864](images/demos/waft.mp4)

[View the full reference board](images/nodes/waft.png)

**Connect:** a sequence to its single input; adjacent frames must be available.
WAFT uses embedded FP16/FP32 models and native Nuke Inference, without Kyven Server
or Model Manager.

**First frame:** select Input Colorspace, **Processing Resolution 512 (Low VRAM)**,
**Precision GPU FP16 (Fast)** and Output Mode. Render with a normal Write,
**EXR, channels = all**. GPU off selects the FP32 CPU path.

**Result:** Motion Vectors (`forward.u/v`, `backward.u/v`) or Smart Vectors
(`smartvector_f01_v01.n_u/n_v/p_u/p_v`). Output is channel data, not visible arrows
or RGB. Copy vector layers into Source if you need RGB and vectors together.

**For a shot:** render normally. Read range settings govern missing neighbors
at sequence boundaries. Before using WAFT with DLSS, verify backward mapping,
direction and units on a moving test frame.

[Full guide and channels](WAFT.md) · [Controls](NODE_CONTROLS.md#waft-smartvector)

## Point Tracker

![The vent in a fixed close-up as the pedestrian covers and reveals it.](images/demos/rooftop-point.gif)

[Watch MP4 · 1024 × 360](images/demos/rooftop-point.mp4)

**Connect and track.** Connect the plate to **Source**. On a clear reference frame, place the pattern box around a distinctive feature. You can place several points, find them inside a **TrackArea** matte, and exclude foreground objects with **Occlusion**. Track forward, backward or both ways.

**Read the example.** The wide view shows when the shoe covers the vent. The close-up shows the tracked square relative to its rim. Frames 34–49 use predicted positions. Frame 50 gives the first visible measurement after the gap. If the point lands off the rim, use **Refine Track** on that point or drag a correction on the slipped frame.

**Use the result.** Export a **Tracker** to edit the trajectories, a match-move or stabilize **Transform** for a 2D composite, or **CameraTracker** user tracks for a subsequent camera solve. [Point tracking workflow](TRACKING.md)

## Planar Tracker

![The inspection grid follows the rooftop floor while shoes and a shadow cross it.](images/demos/rooftop-planar.gif)

[Watch MP4 · 1152 × 576](images/demos/rooftop-planar.mp4)

**Connect and track.** Connect the plate to **Source** and draw a closed spline around texture on one plane. The spline selects the features to track. Four surface corners define the warp for an insert. Use **Perspective** when the viewing angle changes and **Occlusion** to exclude crossing foreground objects.

**Read the example.** The black outline is the tracked roof spline. The grid comes from a CornerPin export of the same solve. Its intersections should stay on the same roof details as the camera moves. The grid is drawn over the shoes for inspection; the pedestrian matte excludes the shoes from tracking. If the grid slips, use **Edit Surface** and key a corner correction.

**Use the result.** Export **Tracked Roto** for an editable moving matte or a **Match-move CornerPin** for an insert. Transform, Tracker and STMap exports are also available. [Planar tracking workflow](TRACKING.md)

## DLSS

![DLSS on the burning car composite, frame 570](images/demos/dlss.gif)

[Watch MP4 · 3840 × 2160](images/demos/dlss.mp4)

[Source](images/examples/dlss-car-source.png) · [DLSS result](images/examples/dlss-car-result.png)

**Connect:** Source to **input 0**. **Input 1 Motion** must be current-to-previous
displacement for temporal processing; **input 2 Depth** and **input 3 Mask** are
optional guides. Install **Kyven DLSS Runtime** in Model Manager. Requires Windows
and NVIDIA RTX.

**First frame:** set Cache Folder / Name / Version, then **Process Current Frame**.
Compare **Result** with **Source**, adjusting Intensity and Preserve Source Color.
Processing Size scales the working image; output retains Source resolution.
The burning-car wipe compares the original composite and the DLSS result on the same frame at native resolution.

**Result:** float EXR RGB reconstruction; the connected Group preserves Source
alpha and auxiliary channels. A mask guides changes rather than replacing output
alpha. Configure Protect Outside Mask when using a guide.

**For a shot:** connect valid Motion, verify channels/direction/units, enable
**Enable Temporal (external vectors)** and process forward from the shot start.
**Load Cache** reopens results without the server or runtime.

[Full guide and temporal limits](DLSS.md) · [Controls](NODE_CONTROLS.md#dlss)

## Check the first result

1. View the right channels: alpha for masks, RGB for fills, vector layers for WAFT.
2. Check Source/mask frame, format and alignment, and that the crop covers the edit.
3. After upstream edits on server-backed nodes, **Refresh Frames** for that scope,
   then Process or Generate again.
4. Test one frame before a range. Folder / Name / Version identifies the shared
   cache; choose another name/version to keep a comparison.

The [control reference](NODE_CONTROLS.md) records actual Nuke controls. Rebuild
figures using the [documented capture workflow](EXAMPLES.md#reproduce-the-capture). Use
[benchmarks](BENCHMARKS.md), [Mage qualification](MAGE_FILL.md#qualification) and
[testing notes](TESTING.md) for measured evidence.
