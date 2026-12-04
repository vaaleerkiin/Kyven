# Real image examples

[Project README](../README.md#real-examples) · [Visual node guide](NODES.md) ·
[Documentation home](README.md)

## Animated comparisons

The [LTX video gallery](NODES.md#ltx-alpha-gen) shows a moving shot through Alpha Gen, Clean Plate and LTX Inpaint (Beta). The [node gallery](NODES.md) also shows one registered frame with a moving divider for
Segment, Refine, Inpaint, Generative Fill and DLSS. On the site you can pause
the divider or drag it to inspect a particular edge. Each reference board opens
at full size. The sections below describe the inputs and outputs.

WAFT shows consecutive frames of the rooftop shot beside their forward flow.
Hue encodes direction and brightness reaches its maximum at 28.8 pixels per frame at the 1152 × 864 input size.
The [tracker examples](TRACKING.md) use the same rooftop shot to show a point
disappearing behind a shoe and a planar grid following the floor.

## Parking lot chase

[![Synchronized motion comparison of the source, actor matte, clean plate and three LTX Inpaint (Beta) edits](images/demos/ltx-pf0061/overview.webp)](images/demos/ltx-pf0061/breakdown.mp4)

In ActionVFX scene **PF0061-01, Clip 1**, a handheld camera pans as a runner crosses a parking lot. Kyven Server processed **49 consecutive HD frames**, numbered **21–69** from the start of the supplied MP4, at **24000/1001 fps**. The comparisons follow the edited areas. Each test produces a new 1920 × 1080 EXR for every source frame. [Original footage from ActionVFX](https://www.actionvfx.com/practice-footage/man-running-from-ground-cracks)

The animated overview samples alternate frames. The MP4 comparisons retain all 49 frames. Each chapter of the breakdown plays twice at the source rate. [Play the five-part breakdown](images/demos/ltx-pf0061/breakdown.mp4) · [Watch all six panels in sync](images/demos/ltx-pf0061/overview.mp4)

| Test | What to inspect | Full-rate comparison |
|---|---|---|
| Alpha Gen | Silhouette, crossing legs and fast hand motion over a checkerboard | [Play Alpha Gen](images/demos/ltx-pf0061/alpha.mp4) |
| Clean Plate | The curb, parking lines and trees as the runner disappears | [Play Clean Plate](images/demos/ltx-pf0061/clean-plate.mp4) |
| LTX Inpaint (Beta) · removal | The same person mask and prompt, reconstructed by the inpainting adapter | [Play removal](images/demos/ltx-pf0061/remove.mp4) |
| LTX Inpaint (Beta) · wardrobe | Sweatshirt color, moving cuffs and folds | [Play wardrobe edit](images/demos/ltx-pf0061/change.mp4) |
| LTX Inpaint (Beta) · ground edit | An orange traffic cone disappears behind the runner. Its reflective bands change width when it reappears. | [Play ground edit](images/demos/ltx-pf0061/add.mp4) |

### Masks and verification

Alpha Gen received the RGB sequence and a loose box around the runner. Its output is shown directly in the matte panel. For removal, the capture combined soft LTX edges with a second per-frame silhouette made by Kyven Segment using the installed SAM 2.1 Small. A soft ground matte covers the cast shadow beyond the shoes. Both removal tests use the same 49 mattes. The wardrobe matte isolates the sweatshirt using the original plate. The cone and fracture mattes track the asphalt with a planar transform and use a foreground holdout where the runner crosses them. [Download the Nuke removal matte](images/demos/ltx-pf0061/runner-and-shadow-matte.zip) · [Additional pavement-fracture trial](images/demos/ltx-pf0061/fracture-test.mp4)

Verification reads the EXRs before presentation encoding. It checks every source alpha sample and all RGB samples outside the edit mattes byte for byte. It also checks the binary support against the original soft matte and resubmits each job to verify cache reuse. The report includes per-frame output hashes, model weights, crop dimensions, prompts and settings. [Capture report](images/demos/ltx-pf0061/capture.json)

For the small ground edit, an **832 × 512** native-pixel crop follows the pavement. Each frame goes through LTX Inpaint (Beta) in those coordinates. The capture copies covered samples back to their original positions using integer offsets, then checks the restored full-frame EXRs. The source MP4 omits color tags, so the capture decodes its named Rec.709 master with the BT.709 matrix and a 2.4 display gamma, and produces sRGB comparisons.

At a coverage threshold of 0.5, the median overlap between Alpha Gen and the independently prompted SAM silhouette was **0.868 IoU** across 49 frames. SAM provides a second model estimate. The checkerboard comparison shows where each part of the predicted edge falls relative to the photographed runner.

The native-resolution edge check covers **1,237,983 pixel observations** across all 49 frames. It compares only the 3–20 px band inside the edit, at least 7 px away from the SAM silhouette, excluding the cast-shadow matte. Against the photographed source in that band, mean absolute RGB error fell from **7.77 to 1.50** on the 0–255 sRGB scale. The 95th-percentile channel error fell from **30 to 7**. The comparison uses the same generation at both settings. [Watch the edge comparison](images/demos/ltx-pf0061/plate-match.mp4)

The moving camera also reveals asphalt behind the runner. At half resolution, **48,893 pixel observations across 40 frames** had at least three unobstructed views agreeing within 12 values per channel. Against their median, mean absolute RGB error was **49.95** with the runner present and **1.51** for the matched Clean Plate. The original pavement around the edit measured **1.97** through the same registration.

An archived comparison on the same 49 HD frames used the retired **Auto Remove** mode. It filled seven keyframes with Big-LaMa and aligned the other 42. The parking stripe and playground behind the runner reappeared with both methods. Auto Remove measured **1.51** on the same visible-asphalt samples. [Archived comparison](images/demos/ltx-pf0061/runner-auto.mp4) · [Measurements](images/demos/ltx-pf0061/runner-auto.json)

On the newly covered pavement outside the body matte, the cast-shadow check measured **463,943 pixel observations**. Mean absolute RGB error against the unobstructed pavement fell from **2.22 to 1.68**. In the **41,462 observations** where the source was at least four values darker than the reference, the error fell from **5.21 to 1.88**. The darker subset measures the visible shadow. The wider footprint also includes road that was already close to the reference. [Compare the moving shadow](images/demos/ltx-pf0061/cast-shadow.mp4) · [Watch the full 1080p result](images/demos/ltx-pf0061/clean-plate-hd.mp4)

### Single-frame removal with only a mask

[![The input traffic cone, LTX Clean Plate, LTX Inpaint (Beta), Big-LaMa and the original empty pavement](images/demos/ltx-pf0061/mask-only.jpg)](images/demos/ltx-pf0061/mask-only.jpg)

Frame 27 shows the added cone in front of the lawn and asphalt. All three methods received this single 576 × 352 native crop and the same mask. No text was entered. The original photograph before the cone was inserted supplies a direct reference. LTX Clean Plate kept the cone. LTX Inpaint (Beta) replaced it with a person. Kyven Inpaint with Big-LaMa Native restored the lawn and road with some texture loss. Mean absolute RGB error inside the opaque matte was **39.93** for the input, **35.93** for Clean Plate, **15.51** for LTX Inpaint (Beta) and **4.11** for Big-LaMa, on the 0–255 sRGB scale. [Single-frame test measurements](images/demos/ltx-pf0061/mask-only.json)

### Slight camera motion

[![The same moving input, three LTX prompts, Auto Remove and the photographed clean background](images/demos/ltx-pf0061/slight-motion.jpg)](images/demos/ltx-pf0061/slight-motion.mp4)

This archived comparison includes a LaMa baseline labelled **Auto Remove**. The current Clean Plate node uses its LTX adapter on both single frames and ranges. For frames 21–37 the camera follows the ground in a 512 × 384 native crop with a slight added drift. In the first trial the cone covers the same surface throughout. The original footage before insertion gives an exact clean reference at every frame. All three prompt trials used LTX Inpaint (Beta) with the same mask, seed, guide expansion and 17-frame window, with source matching disabled.

| Fill | What happened on this shot | RGB error inside the opaque matte | Frame-to-frame error after motion compensation |
|---|---|---:|---:|
| Empty LTX prompt | A white roadside post appeared on the verge. | 8.28 | 2.75 |
| “Remove the masked object and reconstruct the empty background…” | A post remained in the grass. | 8.54 | 2.71 |
| Description of empty grass, curb and asphalt | The road was clear, with softer markings and texture. | 6.64 | 2.47 |
| Auto Remove | Big-LaMa repaired frame 21. Kyven aligned that fill to the following 16 frames. | 4.72 | 1.96 |

Both errors are in 0–255 sRGB units. The temporal column measures changes in the difference from the known clean image after aligning consecutive clean frames using optical flow. Each result preserved all exterior RGB samples and source alpha in the native EXR. [Playback at source speed](images/demos/ltx-pf0061/slight-motion.mp4) · [Settings and per-method measurements](images/demos/ltx-pf0061/slight-motion.json)

The second trial uses the same eight occluded input frames. From frame 29 onward, it supplies the original empty road and a black matte. Auto Remove found photographed references for all eight earlier frames and used zero inpainted keyframes. On those eight frames, adding the reveal reduced the RGB error from **4.72 to 2.19**. [Watch the controlled reveal](images/demos/ltx-pf0061/slight-reveal.mp4)

### Reproduce the parking-lot examples

The current motion test compares LTX Clean Plate with three prompts on LTX Inpaint (Beta). It writes separate `slight-motion-ltx` and `slight-reveal-ltx` files. For the archived Auto Remove measurements above, use the code from the original capture. [Archived benchmark and source revision](https://github.com/vaaleerkiin/Kyven/blob/70764615f179cc2515cdf4c3d30aaeb014655df6/scripts/check_ltx_removal_motion.py)

Place the original Rec.709 HD MP4 on disk and use a Kyven installation with the three LTX adapters and SAM 2.1 Small. The single-frame comparison also uses Big-LaMa Native through the separate Inpaint service. Make FFmpeg available on PATH or set the `FFMPEG` environment variable to its executable. Run these commands from the checkout.

```powershell
.venv/Scripts/python.exe scripts/capture_ltx_examples.py --clip 'D:/shots/PF0061-01_Clip-1_REC709_HD.mp4'
.venv/Scripts/python.exe scripts/build_ltx_examples.py
.venv/Scripts/python.exe scripts/check_ltx_mask_only.py
.venv/Scripts/python.exe scripts/check_ltx_removal_motion.py --prepare --report --runner
```

## Street photograph reference boards

The README reference boards were captured on 2026-11-28 using the project's existing
local street qualification photograph, resized once to **1024 × 540**. The
[source PNG](images/examples/source.png) is the exact input used by these runs.
The source is already sRGB. No generated background, matte or detail was retouched
for the documentation. Layouts add labels and resize previews; the linked raw
results retain their capture dimensions.

Segment, Refine, Inpaint, Generative Fill and DLSS use the actual Kyven engine
services and installed providers. These five examples exercise inference directly,
without automating the Nuke properties UI or its HTTP adapter. WAFT uses the
deployed gizmo and native Nuke Inference in **NukeX 16.0v4**. Hardware was an
**RTX 4070 Laptop 8 GB / 32 GB RAM**.

[Recorded requests, model metadata and image hashes](images/examples/capture.json)
make the capture inspectable. Timings in that file include cache reuse where
`cache_hit` is true; they are not a comparative performance benchmark. The images
demonstrate these particular runs, not universal image quality or temporal stability.

For sequence examples, see the [rooftop tracking guide](TRACKING.md). Two annotated loops show the same pedestrian crossing a tracked area of rooftop floor and covering a point on a roof vent. A separate synthetic example shows recovery after a full-frame occlusion.

## Segment

**SAM 2.1 Small**, balanced profile, full-frame processing, Fill Holes off. Five
positive points select the whole person, using top-left image coordinates:
`(595,200)`, `(605,325)`, `(605,495)`, `(526,395)`, `(686,391)`. The first README
panel overlays these exact points; the second is the model's alpha. The third
multiplies Source by that alpha over a checkerboard to show the cutout.

[Source](images/examples/source.png) · [Alpha](images/examples/segment-alpha.png) ·
[Edge Guide](images/examples/segment-edge-guide.png) · [Cutout preview](images/examples/segment-cutout.png)

## Refine

**ViTMatte Small Composition-1k** consumes the same Source and Segment alpha.
Generate Trimap is on, foreground erosion **5 px**, background dilation **8 px**,
tiles **512 px**, overlap **64 px**, known-tile skipping on. The README shows the
same crop `x=515..710, y=145..390` in Source, prepared trimap and refined alpha.
The current 2048 × 1080 demo uses HQ-SAM 2.1 Large with a subject ROI, followed by ViTMatte Base Distinctions-646 with a 7/11 px trimap and 768 px tiles with 96 px overlap. The web wipe crops around the edge at native pixel density; the MP4 contains the whole frame. [2K Segment matte](images/examples/segment-2k.png) · [2K Refine matte](images/examples/refine-2k.png). The original tiled reference matte contains **10,609 pixels with fractional alpha**.

[Source](images/examples/source.png) · [Coarse alpha](images/examples/segment-alpha.png) ·
[Actual trimap](images/examples/refine-trimap.png) · [Refined alpha](images/examples/refine-alpha.png)

## Inpaint

**Big-LaMa Native**, Standard, Auto crop with **128 px** context, model grow **0**,
edge softness **0**. The removal mask is the real Segment silhouette dilated by
**14 px** at the 1024 × 540 source resolution; this is an explicit mask-preparation
step. The model estimates the hidden storefront and pavement. Its real geometric
and texture artifacts remain visible in the published result.

The capture check verified byte-identical Source RGB outside the removal mask;
**65,717 selected pixels** changed.

[Source](images/examples/source.png) · [Removal mask](images/examples/removal-mask.png) ·
[Actual result](images/examples/inpaint-result.png)

## Generative Fill

The animated wipe uses a new Mage render at 768 px, seed 104 and four steps. The prompt requests an empty sidewalk and a glass entrance ending at its sill. The composite feathers the generated patch into the source. It uses a four-pixel inward mask erosion followed by a four-pixel Gaussian blur, clipped to the removal mask. [Feathered composite](images/examples/generative-fill-feathered.png).


The original reference board uses **Mage-Flow Edit Turbo Q6**, seed **42**, **4 steps**, Processing Resolution **512**,
Auto crop with **256 px** context, model grow **0**, Generation Overlap **32 px**,
Result Mask Grow **0**, inward edge softness **4 px**, Auto Color Match. Seamless
Blend and experimental boundary repair were off. This example was captured with
the earlier worker mask path; current Mage nodes separate model alpha from live
Grow / Erode and Gaussian Blur, both initially 0.
It uses the same prepared removal mask as Inpaint.

Exact instruction:

```text
Remove the man. Restore the storefront and pavement behind him. Preserve the white car and the original lighting.
```

The actual generated storefront and pavement are shown without retouch. The
capture verified Source bytes outside the permission mask stayed identical;
**65,252 selected pixels** changed. This example does not establish consistency
between independently generated video frames.

[Source](images/examples/source.png) · [Permission mask](images/examples/removal-mask.png) ·
[Actual result](images/examples/generative-fill-result.png)

## DLSS

The main wipe uses the burning-car composite on frame 570. Both sides come from the original 3840 × 2160 EXR input and cached Kyven result. The cache manifest records native resolution, native relighting (Preserve Source Color off), HDR rolloff and single-frame processing. The web previews share an sRGB display conversion and are resized to 1920 × 1080; the downloadable MP4 uses the original 3840 × 2160. The [DLSS guide](DLSS.md) also shows a separate Blender object integrated onto the rooftop plate.

### Earlier street reference board

The input photograph is converted from sRGB to scene-linear RGB and written as a
32-bit float EXR with opaque alpha. **Kyven DLSS Runtime**, Temporal **off**,
Processing Size **1**, Intensity **1**, Preserve Source Color **on**, HDR Rolloff
**on**, no Motion/Depth/Mask guides. The output EXR is converted to sRGB for its
README preview; it is not an exposure-adjusted comparison.

Source and Result use the same detail crop `x=490..730, y=135..405`. Difference
is `clip(abs(result_sRGB8 - source_sRGB8) * 8, 0, 255)`. It visualizes where the
display pixels changed rather than claiming every change improves the image.
The float EXR stays in the local capture work directory.

[Source](images/examples/source.png) · [Actual result, sRGB preview](images/examples/dlss-result-srgb.png)

## WAFT SmartVector

**Deployed WAFT-a1 FP16 v5**, five iterations, Processing Resolution **512**,
Grid Suppression **1**, Edge Threshold **0.25**, Motion Vectors output. Native
Nuke Transform creates a controlled photographic pan: frame 2 has zero offset,
frame 3 has **+8 source pixels horizontally**. Adjacent frames are evaluated by
the real deployed WAFT Inference operators.

The measured interior median is **forward.u = 8.0145 px**,
**forward.v = 0.0010 px**, excluding a 32 px border. The flow preview maps
`atan2(v,u)` to HSV hue and `clip(magnitude / 16, 0, 1)` to brightness, with full
saturation. Its near-uniform color is the expected visualization of this pan.
This is real inference on photographic pixels with controlled motion; it is not
a recorded moving-person sequence and does not qualify occlusions or deformation.

[Frame 2](images/examples/waft-frame-2.png) · [Frame 3](images/examples/waft-frame-3.png) ·
[Actual forward-flow visualization](images/examples/waft-forward-flow.png) ·
[Float forward vectors, NPZ](images/examples/waft-forward-vectors.npz)

## Reproduce the capture

Requires the existing installed SAM, ViTMatte, Big-LaMa and Mage weights, Mage's
private runtime, prepared DLSS runtime and the complete deployed WAFT folder.
The script does not download missing models automatically. Run from the checkout:

```powershell
.venv/Scripts/python.exe scripts/capture_node_examples.py
& 'C:\Program Files\Nuke16.0v4\Nuke16.0.exe' --nukex -i -t --gpu scripts/capture_waft_example.py
.venv/Scripts/python.exe scripts/build_node_examples.py
```

The first command defaults to the checked-in source. `--source path/to/plate.png`
can select the local original during capture; the point coordinates are specific
to this street frame. Use a separate Nuke process so the artist's open script is
not touched. Inference and native EXR work files remain under
`.runtime/documentation-real/`. The final command copies selected results into
`docs/images/examples/` and rebuilds the six Markdown preview PNGs under
`docs/images/nodes/`. All README image references are relative repository paths
and work on GitHub without a local server.
