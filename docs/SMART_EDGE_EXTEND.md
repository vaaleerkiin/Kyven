# Smart Edge Extend

Choose **Nodes > Kyven > Smart Edge Extend** after restarting Nuke. The native
`KyvenSmartEdgeExtend` operator runs on demand in the Viewer and on Write.
It uses Nuke's in-memory render cache and needs no server, export or Process
button. The bundled build targets Windows x64 and Nuke 16.0 (tested on 16.0v4).
Create a fresh node to replace a cached Group in a shot. Saved Groups retain
their existing behaviour, including legacy CleanPlate connections.

## Connect and view

1. **Source** takes one RGBA stream in the project's linear working space.
   Copy your matte into the original plate's `rgba.alpha` if it is separate.
   Leave **Input Mode** at **Unpremult** for straight RGB. Choose **Premult**
   if the input has already been multiplied by that matte.
2. Optionally connect **Vectors** to [WAFT SmartVector](WAFT.md) fed by the
   original plate. Choose **Smart Vectors** on WAFT. Raw motion EXRs with
   both forward and backward channels also work. Match the format, pixel
   aspect and frame numbering. Set Read ranges to the actual clip. The
   solver aligns changing data windows in plate coordinates.
3. Connect the node to the Viewer. Choose **Premult RGBA** for an Over on a
   new background. The default **Straight RGBA** exposes extended colour for
   further filtering. Premultiply that result once before compositing.
4. View **Repair Mask** in RGB. White permits colour replacement under the
   matte, grey blends and black protects the input. **Motion Guide** shows
   foreground motion in green and background motion in red inside the band.
   Strong colour spill reduces the green signal before foreground locking.
   Black indicates absent or ambiguous motion. **Alpha** displays the output
   matte. **Source + Alpha** shows the original straight plate and matte.

The CPU solver estimates foreground colour from the interior. It compares
raw vectors on both sides of the edge before repairing unreliable motion.
For each adjacent frame it checks reverse motion, coverage and colour at the
warped position. When confidence is low it falls back to spatial recovery.
WAFT's **Use ROI** limits inference. Leave room for the subject's movement
and context. Outside the box or when both directions are zero the node still
cleans RGB spatially. Turn off **Use Vectors** to adjust the spatial result
without loading WAFT via this node. This affects both Viewer and Write.
Turn it back on for motion guidance and temporal recovery. The first request
can take several seconds while Nuke loads the model. **Source + Alpha** and
**Alpha** with **Refine Alpha** at zero also skip the Vectors input.

## Controls

| Control | Default | Effect |
| --- | --- | --- |
| Extend Size | 16 px | Continue straight colour beyond zero alpha. Set to zero to disable the pad. |
| Inner Band | 12 px | Maximum depth for cleaning a contaminated opaque contour. Zero preserves RGB at and above Preserve Core. Narrow bands can leave a bright rim. |
| Preserve Core | 0.98 | Alpha threshold for measuring the opaque interior. |
| Protect Detail | 1 | Preserve foreground texture, thin lines entering the core, highlights and shadows. Lower to allow more replacement. |
| Edge Mix | 1 | Blend repaired RGB with the original under the matte. This does not control alpha or the outside pad. |
| Use Vectors | On | Disable to work spatially while leaving the Vectors cable and settings in place. |
| Temporal Radius | 2 | Request up to four neighbouring frames per side. The window shortens at clip ends. |
| Temporal Strength | 0.85 | Scale the contribution from accepted neighbours. Zero skips adjacent frames. |
| WAFT Edge Guide | 0.85 | Use the current motion field to distinguish the two sides of the contour even at radius zero. |
| Lock Foreground | 0 | At 1, preserve RGB and coverage where Motion Guide green is at least 0.55, feathering down to 0.12. Lower the lock when motion follows the spill. |
| Refine Alpha | 0 | Zero passes through the exact Source alpha. Raise to adjust partial coverage using colour and motion. Requires usable vectors and WAFT Edge Guide. |

On a locally uniform background, Protect Detail estimates the background
contribution from nearby exterior pixels. It uses the source colour and
coverage to recover highlights and shadows before blending in neighbouring
frames. A narrow bright feature must continue into the opaque interior.
Multicoloured or striped backgrounds reduce confidence in both checks.

Start with Refine Alpha off. Compare the original with the repaired edge
before increasing it on holes in the matte. High values can fill intended
gaps or change motion blur. Zero coverage is never expanded in alpha.
Neither motion nor colour can recover texture missing from every frame.

## Native build

From a Visual Studio 2022 developer shell with CMake and the installed NDK,
build the matching module and copy it while Nuke is closed.

```powershell
cmake -S hosts/nuke/native -B .runtime/edge-native/build -A x64 -DNUKE_ROOT="C:/Program Files/Nuke16.0v4"
cmake --build .runtime/edge-native/build --config Release --target KyvenSmartEdgeExtend
Copy-Item .runtime/edge-native/build/Release/KyvenSmartEdgeExtend.dll hosts/nuke/native/16.0/win64/
& "C:/Program Files/Nuke16.0v4/Nuke16.0.exe" --nukex -i --safe -t tests/nuke/smart_edge_live.py
```

[Local footage tests and scripts](../development/waft/edge_experiment/README.md)
include a separate [non-commercial FBA comparison](FBA_EDGE_TEST.md). The
native operator has no dependency on FBA.

## Legacy cached Groups

Saved Groups use their existing cache, server and Process controls. Their
local job format is documented below for compatibility.

`POST /v1/jobs/edge-extend` accepts absolute `source` and `output` EXR paths,
integer `radius` in 0–256 and a `temporal` object. The source stores straight
linear RGB with packed alpha. Each entry in `temporal.frames` is a pair of
absolute paths to the packed source and raw vectors in chronological order.
`center` is the zero-based current index with at most four frames per side.
For spatial mode use an empty list and center 0. Set `strength` in 0–1,
`preserve_core` in 0.9–1 and integer `inner_band` in 0–24.

Use `smartvector_f01_v01.n_u/n_v/p_u/p_v` from WAFT or both
`forward.u/v` and `backward.u/v` in Nuke pixel units. The cache stores float
straight RGBA plus a private `kyvenCore.A` mask to restore original working-space
RGB in Nuke. The group's output exposes RGBA only. Requests without `temporal`
retain the legacy optional background contract.
