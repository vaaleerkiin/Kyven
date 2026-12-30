# Kyven Foreground Recovery

Choose **Nodes → Kyven → Foreground Recovery** in Nuke 16.0 on Windows x64.
The native class is `KyvenForegroundRecovery`. Restart Nuke after installing
the plug-in. The operator runs on the CPU when Nuke requests the frame.
The spatial recovery needs no model. Both modes run inside Nuke, with no
server, Process button or intermediate files. A live WAFT input runs its
own model inside Nuke.

## Connection

Copy the soft matte into the original scene-linear plate's `rgba.alpha`.
Leave all four channels together on **Source**. **Vectors** is optional.

```text
Plate + copied alpha → Source  ┐
                              ├ Foreground Recovery → Premult → Merge (over)
Plate → WAFT         → Vectors ┘
```

The default **Unpremult** input expects straight plate RGB, including the
background under the zero-alpha pixels. If RGB is already multiplied by
alpha, select **Premult** input. The original background colour is unavailable
where premultiplication has made the pixel black.

Choose **Straight RGBA** for extended colour and a separate downstream Premult.
With **Premult RGBA**, connect directly to Merge. **RGB Difference** shows
the absolute difference in straight colour. All outputs retain the source alpha.

## Adjusting the edge

| Control | Default | Effect |
| --- | ---: | --- |
| Inner Band | 7 px | Clean spill reaching inside the opaque edge. Zero protects pixels at or above Core Threshold. |
| Core Threshold | 0.94 | Select the interior used for colour samples. This does not change alpha. |
| Extend Size | 16 px | Continue RGB beyond half coverage and blend back to the plate over a further 14 pixels. Zero leaves fully transparent pixels unchanged. |
| Spill Suppression | 1 | Reject interior samples that resemble the backing tint. Lower it if object colours match the background. |
| Mix | 1 | Blend the result with the input in straight RGB. At zero, only the selected premultiplication conversion applies. |

The filter estimates local foreground and background colours at several scales.
It uses the original alpha to invert their blend with regularization when the
inverse is unstable. Deep interior pixels pass through unchanged. Nearby surfaces
can still lend colour to each other, especially when fingers cross dark clothing.
Reduce Inner Band or Mix in these areas. A fully transparent source has no donor
region. To check the extension outside the matte, view the straight RGB
before Premult. After Premult the extension is hidden wherever alpha is zero.

## Optional WAFT stabilization

Connect **WAFT** from the original moving plate, using either **Smart Vectors**
or **Motion Vectors** at the same format as Source. Include the whole moving edge
plus context in the WAFT ROI. A disconnected Vectors socket keeps the original
single-frame result. Existing one-input scripts can keep their wiring.

| Control | Default | Effect |
| --- | ---: | --- |
| Use Vectors | On | Enable tracking when Vectors is connected. Turn off to skip that branch while adjusting the edge. |
| Temporal Radius | 1 | Read up to one or two neighbours on each side, within the shot range. Zero disables tracking. |
| Temporal Strength | 0.65 | Amount of confidence-weighted RGB stabilization. Turn down if a fast detail trails. Zero skips tracking. |

The node reconstructs neighbouring colours from Source, follows the vectors
in both directions and checks the return path, alpha and colour agreement.
Only the edge and its extension can receive temporal corrections. Zero motion
(including outside a WAFT ROI), inconsistent tracks and rejected samples leave
the current frame's spatial result in place. The filter has no playback history.
Connecting a live WAFT can add model startup and neighbouring frame costs.
This is an interactive Nuke node, with no guarantee of real-time playback.

## Development

The Windows 16.0 build is in `hosts/nuke/native/16.0/win64`. To rebuild with
the matching NDK, configure the CMake project under `hosts/nuke/native` with
`NUKE_ROOT` pointing to the Nuke installation and build the
`KyvenForegroundRecovery` target in Release mode. The shared CPU utilities
are in `SmartEdge.h`. The plugin does not link to the Smart Edge Extend DLL.
Run `tests/nuke/foreground_recovery.py` and
`tests/nuke/foreground_recovery_motion.py` in Nuke terminal sessions
to check the modes, alpha pass-through, tiled edges, save/reopen behavior,
both vector formats, motion rejection, frame limits and disconnection.
