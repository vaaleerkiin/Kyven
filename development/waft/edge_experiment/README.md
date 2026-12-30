# Kyven Smart EdgeExtend · PF0061-01

Local experiment for frames 39–51. The Nuke script is for review. It does not install a node, load a model in the UI or change the Kyven server. All renders and caches stay in `.runtime/waft-edge-pf0061/`. The FBA comparison is for non-commercial testing only.

The [native operator](../../../docs/SMART_EDGE_EXTEND.md) runs directly in Nuke.
Run `nuke_native.py` with Nuke 16.0 `--nukex -i --safe -t` from the repository
to save and reopen the two live scripts in `.runtime/edge-native`. This requires
the local City 1032–1036 RGBA and vector sequences as well as the PF0061 media
and WAFT. Viewer inputs 1, 2 and 3 show the default matte, original and maximum
alpha refinement. Input 6 locks foreground detail. For the labelled PF0061 comparison, run
`review.py --live --out .runtime/edge-native` with the project Python and FFmpeg.

The separate `nuke_live.py` test runs the previous cached Group
with an isolated server in Nuke terminal mode. It builds the editable graph in
`.runtime/waft-roi-rgba/Kyven-Smart-Edge-Extend.nk` and renders both output modes after
reopening it. Viewer inputs 1 and 2 compare the result and original over the same
background. Input 4 displays the plate while editing WAFT's native ROI.
Run `review.py --live` after that test to compare the Nuke EXRs against Original and FBA.

## Footage and settings

The old script in `.runtime/fba/NON-COMMERCIAL-TEST` uses the linear 1920×1080 plate in `.runtime/ltx-pf0061/linear` and the artist's LTX_Alpha_FrameHold_x4. Its original standalone matte cache is missing. Both saved 32-bit EXR passes contain the identical input alpha, with no difference between Original and FBA. Multiplying the original plate by that channel exactly reproduces the saved Original premultiplied RGB on every frame. No FBA colours, estimated alpha, clean plate, hand tracking points or new segmentation enter the WAFT reconstruction.

The preferred comparison is in `wide/`. Settings are Extend Size 16 px, Temporal Radius 2, Temporal Strength 0.85, Preserve Core 0.98 and Inner Band 12 px. The last control allows colour repair of contaminated opaque pixels near the silhouette. Beyond the band the original straight RGB is copied exactly. Use Inner Band 0 for strict preservation wherever A ≥ 0.98. Only alpha is copied exactly everywhere for both presets. Straight carries RGB padding, Premult contains straight × A. Both outputs are full-frame float32 RGBA. Outside the process box RGB passes through where A > 0 and is zero otherwise.

## Review

Open `PF0061-Review.nk` in the output directory. Press 1 for Original, 2 for FBA, 3 for the 12 px pass, 4 for the earlier 9 px pass, 5 for strict preservation, 6 for the old contour, 7 for Straight, 8 for weights and motion, 9 for the source, 0 for the context crop. The historical before, strict and 9 px renders come from earlier iterations and differ in more than one setting. For a controlled comparison with no temporal help use the spatial baseline in the report.

Adjust ProcessingROI in the viewer. WithContext adds a 64 px margin by default and has a button to export the box to `roi.json` for a new offline measurement. Moving a box does not recompute the existing reads. The tested ROI is [496, 112, 1168, 896] in Nuke coordinates, 672×784 including context. Cover the full motion across the range plus room for the extension.

SampleNext and SamplePrevious demonstrate the basic donor lookup with native TimeOffset and STMap. Use full-resolution **motion** channels in pixels. For a native smartvector layer first use VectorToMotion as in the WAFT gizmo. For the next frame the UV is ((x+0.5+forward.u)/width, (y+0.5+forward.v)/height). The previous frame uses backward. The demo exposes raw samples before repair or rejection. The batch code uses a top-left array origin and flips V once when importing motion. Missing directions at the clip ends are not queried.

## How it works

1. Load the checked local WAFT-a1 Cattery export using the zip extraction pattern in `../tools/repair_devices.py`. Convert only the network inputs to sRGB. Compute both directions for each of the 12 pairs and cache the float displacements.
2. Start with Kyven's spatial `extend_rgb`. Guide colour and motion from high-coverage inner pixels. Downweight inconsistent vectors using the endpoint's reverse flow. Blend the original plate back gradually with distance into the opaque region. Alpha alone was admitting a narrow strip of parking-lot colour on frame 45.
3. Compose maps at the advected coordinates for longer tracks. Weight by bounds, forward-backward consistency, target coverage, distance, colour agreement and time. Test the exact point and a separate inward point. The latter is a nearby colour prior, not evidence that the actual hidden surface became visible.
4. Combine accepted colours in linear light. In areas with no donors use the spatial estimate. Reflect a short strip of texture outwards where supported, falling back to the nearest cleaned edge. Unobserved, wholly transparent detail cannot be recovered uniquely. The bright-backing rejection was tuned on this clip and needs other material before general use.
5. The motion EXR contains forward and backward XY, original A and the contribution weights in RGB. R is direct, G is inward, B is their sum. These are blend weights, not calibrated probabilities.

## Reproduce from the Kyven root

Use the existing project environment. On this workstation the FFmpeg path is supplied explicitly. Use a fresh output directory for each run. The scripts need the local reference passes and media.

```powershell
$p = '.venv/Scripts/python.exe'
$d = 'development/waft/edge_experiment'
$o = '.runtime/waft-edge-pf0061'
$env:FFMPEG = 'C:/Program Files/Shutter Encoder/app/Library/ffmpeg.exe'
& $p "$d/test_experiment.py"
& $p "$d/measure.py" --out "$o/new" --nuke-roi "$o/roi.json"
& $p "$d/evaluate.py" --out "$o/new" --inner-band 12
& $p "$d/review.py" --out "$o/new"
```

Omit `--nuke-roi` and its argument for the original box. A custom ROI changes the processed area, while the review camera remains fixed on the runner. To use the supplied motion cache without invoking the neural network, copy `wide/waft.json` into a fresh output directory and pass `--motion-exr "$o/wide"` to evaluate.py. This was replayed on all 13 frames with identical float32 straight pixels. The standalone channels.py and nuke_review.py scripts rebuild the specific local review package, including historical reads. The latter writes the review .nk and ROI JSON and must run in a clean Nuke terminal.

`measure.py --cpu` selects the local FP32 model. The real measurement used GPU FP16. No CPU speed or automatic OOM recovery is claimed. Reduce the ROI if needed. The short evaluation retains all frames and flows in host RAM. A production worker would need a bounded window. The optional `--fba-noncommercial` timing run uses the existing local test export in a separate process.

## Measurements and limits

RTX 4070 Laptop, 8 GB. See `waft.json`, `fba-NON-COMMERCIAL-TEST.json` and `wide/report.json`. The two model measurements use the same ROI and warm GPU, including transfers and conversion, excluding disk I/O. The original premultiply runs on CPU over the full frame. WAFT takes 0.263 s per direction, 0.485 s per output amortized, plus 0.328 s per output for CPU reconstruction including full-frame assembly. Loading the WAFT model took 2.57 s and two initial warm-up calls took 29.03 s together. VRAM is the PyTorch allocator peak, excluding driver, desktop and Nuke. FBA visuals are the old full-frame Nuke renders. Timing is a separate local TorchScript run.

Mean absolute difference of straight sRGB colours at 7,540 common motion-compensated edge correspondences, on a 0–255 scale, was 21.02 Original, 9.48 FBA, 5.64 spatial only, 5.06 with WAFT. Both alphas are between 0.2 and 0.9 and differ by less than 0.15, with cycle weight above 0.5. This is a stability proxy. It favours smooth output and uses WAFT correspondences, so it cannot establish true colour accuracy. The visible improvement at the cuff is largely spatial. Some spill remains at frame 44, and fine textures such as the shoe and hair can soften. The displayed video has four real-speed loops and four quarter-speed loops without motion interpolation. The lower inspection window switches to the raised hand at 47.

## Model provenance

The [WAFT source](https://github.com/princeton-vl/WAFT/blob/main/LICENSE) uses BSD-3-Clause. The exported a1 model uses [Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2#license) under Apache-2.0. The [authors recommend the a1 checkpoint](https://github.com/princeton-vl/WAFT#model-zoo). No separate explicit commercial grant for that checkpoint was located, so confirm the checkpoint terms before distributing a commercial product. [FBA weights](https://github.com/MarcoForte/FBA_Matting#models) are for non-commercial comparison only. No weights or artist footage are bundled with this source.
