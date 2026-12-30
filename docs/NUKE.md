# Kyven Tools for Nuke

[Documentation home](README.md) · [Install](INSTALLATION.md) · [Segment](SEGMENT.md) ·
[Refine](REFINE.md) · [Inpaint](INPAINT.md) · [Generative Fill](GENERATIVE_FILL.md) ·
[Troubleshooting](TROUBLESHOOTING.md)

Segment, Refine, Inpaint, Generative Fill and DLSS process their inputs on the local server. Under **Kyven → LTX**, use **Alpha Gen** for a video matte and **Clean Plate** to reconstruct the full background. WAFT runs inside Nuke. The two trackers have their own solve and export controls. [LTX examples](EXAMPLES.md#parking-lot-chase) · [Tracking workflow](TRACKING.md) · [WAFT setup](WAFT.md)

## Choose a node

| Goal | Node | Detailed guide |
| --- | --- | --- |
| Follow a marker and correct drift | **Kyven Point Tracker** | [Point and planar tracking](TRACKING.md) |
| Move a spline or corner-pin an insert to a surface | **Kyven Planar Tracker** | [Point and planar tracking](TRACKING.md) |
| Roto one frame or track through a shot | **Kyven Segment** | [Segment](SEGMENT.md) |
| Turn a coarse mask/trimap into soft alpha | **Kyven Refine** | [Refine](REFINE.md) |
| Remove an object and rebuild background | **Kyven Inpaint** | [Inpaint](INPAINT.md) |
| Create a first-pass foreground matte from video | **Kyven → LTX → Alpha Gen** | [LTX Alpha Gen](LTX_ALPHA.md) |
| Generate a full-frame background across a shot | **Kyven → LTX → Clean Plate** | [LTX Clean Plate](LTX_CLEAN_PLATE.md) |
| Edit a still frame using a text instruction | **Kyven Generative Fill** | [Generative Fill](GENERATIVE_FILL.md) |
| Apply optional RTX neural reconstruction | **Kyven DLSS** | [DLSS](DLSS.md) |
| Recover and extend RGBA edge colour with unchanged alpha and optional WAFT vectors | **Foreground Recovery** | [Live RGB recovery](FOREGROUND_RECOVERY.md) |
| Clean and extend straight RGB under a supplied matte | **Smart Edge Extend** | [Source RGBA and Vectors](SMART_EDGE_EXTEND.md) |
| Generate motion or smart vectors from a sequence | **WAFT SmartVector** | [WAFT](WAFT.md) |

Typical roto graph:

```text
Source -------------------------> Refine Source (input 1)
Source -> Segment ---------------> Refine Mask (input 0) -> composite

Segment Output = Source + Alpha: Refine Generate Trimap from Mask ON
Segment Output = Edge Guide:     Refine Generate Trimap from Mask OFF
```

Typical paint-out graph:

```text
Source ---------------------> Inpaint Source (left input)
Paint / Segment removal mask -> Inpaint Mask (right input)
```

## Connect Nuke

Run `install.cmd`, then add the repository host folder to the user's existing `.nuke/init.py`:

```python
import nuke

nuke.pluginAddPath("D:/Kyven/hosts/nuke")
```

Replace the path with the actual repository location and restart Nuke. Kyven appears under
`Nodes > Kyven`. The installer deliberately does not edit Nuke settings. See
[Installation](INSTALLATION.md) for requirements, updates, moving the repository, and unattended
setup.

## Create and update nodes

Open **Nodes > Kyven** for the image tools and WAFT. Point Tracker and Planar Tracker are under **Kyven > Tracking**.

On Windows with Nuke 16.0, create a fresh [Smart Edge Extend](SMART_EDGE_EXTEND.md)
for live Viewer updates. Connect one RGBA Source and optional WAFT vectors.
Existing cached Groups keep their original processing controls.

After updating Kyven, restart Nuke and reopen the script. If a saved Group has an older panel, select it and use the matching **Upgrade Selected … Node** command in the Kyven menu. For a tracker, use **Tracking > Upgrade Selected Tracking UI**. For WAFT, install the complete Cattery folder and create a fresh node. [WAFT installation](WAFT.md)

## Shared processing behavior

| Node | Test the playhead frame | Process a sequence |
| --- | --- | --- |
| Segment | **Process Current Frame** | **Process Frame Range** tracks the object from its key frame to both ends of the range. |
| Refine | **Process Current Frame** | **Process Frame Range** refines each Source/Mask pair independently. |
| DLSS | **Process Current Frame** | **Process Frame Range** processes in order. For temporal history, connect Motion and start at the shot boundary. |
| Inpaint | Leave **Frame Scope** at **Current Frame** and click **Process Current Frame**. | Switch **Frame Scope** to **Frame Range**, then click **Process Frame Range**. |
| Generative Fill | Enter a prompt and click **Process Current Frame**. | Switch **Frame Scope** to **Frame Range**, then click **Process Frame Range**. Each frame is generated independently. |
| LTX Alpha Gen and Clean Plate | **Process Current Frame** | **Process Frame Range** uses the video window to build the matte or background. |

For Segment, Refine, Inpaint, Generative Fill and DLSS, **Range** defaults to **Global** on new nodes. Global uses the project's first and last frames. **Input** follows the connected Source. **Custom** exposes editable First and Last fields and includes both endpoints. Segment, Refine and DLSS keep the single-frame action available with any range selection.

Manual processing turns **Live Current Frame** off. Use the progress window to follow or cancel the job. Completed cached frames remain available after cancellation. Turn Live back on when you want timeline or settings changes to trigger another preview. Start Generative Fill with the Process button for the selected scope.

## Inputs and channel handling

- Segment has one Source input.
- DLSS has Source, Motion, Depth and Mask inputs; Motion is required for temporal processing. See [DLSS setup](DLSS.md#setup).
- Refine, Inpaint and Generative Fill show **Source** on the left (input 1) and
  **Mask** on the right (input 0).
- LTX Alpha Gen uses **Source** on input 0 and **Mask** on input 1. Clean Plate calls input 1 **CropGuide**. See each guide for how the alpha affects processing.
- Refine, Inpaint and Generative Fill always read Mask **alpha**. Copy an RGB-only
  mask into alpha with Shuffle/Copy upstream; there is no Alpha/Red selector.
- Segment, Refine, Inpaint, Generative Fill and WAFT convert model RGB to sRGB
  from the active project working space. Inpaint and Generative Fill convert
  the generated RGB back to the same working space.
- DLSS uses linear Rec.709 float RGB when the project provides a valid OCIO
  transform. Tagged EXR results convert back to the working space on readback.
- Masks, mattes, trimaps, alpha, motion vectors and depth use their original
  numeric values.
- When a model transform is unavailable, RGB models use the built-in sRGB
  transfer and DLSS passes float RGB through. Inpaint, Generative Fill and WAFT
  offer an **Input Colorspace** override for explicitly encoded inputs like
  Rec.709. If Nuke rejects the entire OCIO configuration and raw file I/O is
  unavailable, Kyven reports the project setting to correct before retrying.

The graphs update on project color changes and input snapshots are checked
against the active working space. Regenerate older ACES Inpaint or Fill caches
if their RGB was created before project gamut conversion was available.

## Processing ROI

Processing ROI is an optimization crop, not a final output crop. Kyven crops the inference input,
translates prompts/masks, runs the selected provider, and restores the result to the full Source
format. Invalid or empty ROIs safely fall back to the full frame.

Segment can animate ROI during tracking. Refine, Inpaint and Generative Fill support Auto/Manual/Full crop behavior
described in their node guides. A smaller ROI can improve effective detail and reduce work, but model
internals mean performance and VRAM do not always scale directly with crop area.

## Artist cache

Choose a **Cache Folder**, use the node name or a shot-specific **Cache Name**, and start with **Version** `v001`. **Cache Frames** prepares missing or invalid inputs. After upstream edits, set the range to the changed frames and use **Refresh Frames** to render those inputs again. **New Cache Version** uses the next available version and preserves earlier files.

Segment, Refine, Inpaint and Generative Fill write PNG sequences. DLSS, Alpha Gen and Clean Plate write EXR sequences. Their published frames use the following layout.

```text
<Cache Folder>/
└── <Name>/
    └── <Version>/
        ├── <Name>_<Version>.1001.png  (or .exr)
        ├── <Name>_<Version>.1002.png  (or .exr)
        └── _kyven_work/
```

Alpha Gen uses `alpha.%04d.exr` and Clean Plate uses `clean.%04d.exr`. A single-frame render adds or replaces that frame in the version root. The selected Cache Folder remains the home of the input snapshots, manifests and public results, including on UNC paths and mapped SMB drives.

On SMB, allow temporary disk space on the workstation for input copies, worker scratch and encoded frames. Kyven checks the bytes copied to the share before replacing each destination, checks the published files again, and commits the manifest last. If publishing fails after generation, [retry the same job after reconnecting](TROUBLESHOOTING.md#smb-interruptions) to reuse verified work.

The field is labelled **Cache Name**. The UUID is not part of the
public path. Two nodes with the same Folder, Name, and Version intentionally share and may overwrite
the same sequence.

The version root contains the public result sequence and `_kyven_work/`. Private data is organized
below that directory:

```text
_kyven_work/
├── source/       exported frames and the Segment tracking pool
├── manifests/    deterministic cache metadata
├── raw masks
├── logits and confidence trimaps
└── model-specific masks, previews, and generated patches
```

Each node writes single frames and sequences to the same public sequence. In Segment, tracking updates the frames in the selected direction. Changing Cache
Folder, Name, or Version reconnects an existing matching sequence. This lets another application or
artist read `<Name>_<Version>.%04d.png` (or `.exr` for EXR nodes) without understanding Kyven internals.

Cache actions:

- **Create Result Read** opens the cached matte or RGB sequence in a regular Nuke Read. For Generative Fill this is the base image. Write the Group output to include live color and edge adjustments.
- DLSS also provides **Load Cache** to reconnect a previously rendered sequence.
- **Delete Node Cache** removes only the selected Name/Version after confirmation.
- **Delete All Kyven Cache** appears only on legacy UUID-cache nodes and affects only
  `.runtime/nuke_cache`; it never deletes artist-selected cache roots or models.

The delete actions above apply to Segment, Refine, Inpaint and Generative Fill;
consult the [DLSS cache guide](DLSS.md#resolution-memory-and-cache) for DLSS.
Successful outputs are atomic. Manifests include the source/prompt/settings/model identity and
validate every required file. Independent ranges reuse valid frames after interruption. Incomplete
SAM 2 temporal state is restarted even if individual mask files exist.

## Outputs

Output selection uses native Nuke branches and never reruns a model.

- Segment: Source + Alpha, Alpha, Cutout, Source + Edge Guide, Edge Guide, Bypass.
- Refine: Refined Matte, Source + Refined Alpha, Refined Cutout, Trimap,
  Source + Trimap Alpha, Trimap Cutout, Source (Bypass), Tile Preview.
- Inpaint: Result, Result + Mask Alpha, Result Premult, Generated Patch, Difference, Source.
- Generative Fill: the same six output labels as Inpaint, but Result preserves
  Source alpha/AOVs; mask modes use result permission alpha, not model-only growth.
- DLSS: Result (reconstructed RGB with source alpha and auxiliary channels), Source.

- LTX Alpha Gen writes an EXR matte. **Source + Alpha** puts it on the plate and **Cutout** shows it premultiplied.
- LTX Clean Plate writes full-size EXRs. **Source** lets you compare the edit with the input. [LTX video examples](EXAMPLES.md#parking-lot-chase)

See the [Segment](SEGMENT.md), [Refine](REFINE.md), [Inpaint](INPAINT.md),
[Generative Fill](GENERATIVE_FILL.md) and [DLSS](DLSS.md) guides for exact output
semantics.

## Models and server controls

**Model Manager...** installs or removes only trusted catalog models and their pinned runtimes.
Downloads activate only after exact size and SHA-256 verification. **Refresh Models** updates the
node list and hardware advice. See [Models and safety](MODELS.md).

The adapter starts a hidden external Python process on `127.0.0.1:18788` and checks that its API matches the host adapter. A
random bearer token in `.runtime/server.token` protects every request. Nuke never imports PyTorch,
CUDA, or model implementations.

Server-backed nodes expose **Start Server** and **Stop Server** near Status. Use Stop followed by Start after
an update if a stale process remains. The newest output is written to `.runtime/server.log`.

## Current limitations

- one object per Segment node;
- partially completed SAM 2 tracking memory cannot yet resume;
- Refine, Inpaint and Generative Fill ranges are frame-independent;
- the Nuke adapter is currently developed and tested primarily on Windows;
- node layout and API may still change during pre-alpha.

Continue with the [visual guide](NODES.md) or the detailed node guides. For
failures, go directly to [Troubleshooting](TROUBLESHOOTING.md).

## Input preparation and processing

Each node keeps one working format for inputs:

- Segment: one high-quality JPEG per frame, shared by single-frame segmentation and SAM2 tracking.
- Refine: uncompressed TIFF for source and mask.
- Inpaint: uncompressed TIFF for source and masks.
- Generative Fill: the shared Inpaint TIFF preparation for Source and masks,
  with its own prompt, sampling-mask and result-permission settings.
- LTX Alpha Gen: display-encoded RGB and optional crop-guide alpha. Clean Plate uses linear Rec.709 EXRs for Source.
- DLSS: one multilayer 32-bit float EXR per frame for HDR source, alpha and selected
  external guides, with lossless ZIP compression.

| After this change | Action | What happens |
| --- | --- | --- |
| First render or a longer range | Process the frame or range directly. | Kyven prepares missing inputs and reuses valid snapshots. |
| You want to prepare a range before inference | Choose the range and click **Cache Frames**. | Nuke exports the missing or invalid inputs. Processing can use them later. |
| Upstream pixels or mattes changed | **Refresh Frames** over the affected range, then process again. | Nuke exports the edited pixels before the model uses them. |
| You want to keep both versions of a result | Choose a new **Version** before processing. | The previous public sequence stays in its own version folder. |

Input inventory uses `_kyven_work/inputs.sqlite3`, with legacy JSON receipt compatibility.
Segment uses one `source/tracking_pool` independent of the selected range. Extending a range
adds only new frames. SAM2 gets a temporary view using local hard links where supported.
For SMB inputs it uses verified copies in local scratch. Verified older range JPEGs can be adopted without
rendering again. New paths replace older PNG/mask exports without deleting previous files.

Inpaint model-mask setting changes invalidate prepared snapshots. Nuke renders each contiguous
range of missing inputs in one pass. Each completed file enters the transfer queue immediately.
On SMB, up to four workers publish and verify individual files while Nuke renders. At most eight
files can be in flight, plus the current render and temporary encoding buffers. **Refresh Frames**
still evaluates the upstream graph, even when Kyven can skip replacing byte-identical files.

On Windows shares that supply stable file IDs and change times, **Cache Frames** compares a
directory listing with the verified input records. This also works after restarting Nuke.
Older records may need one full SHA-256 check. If a file changed or its identity is unavailable,
Kyven checks the file individually. The selected cache folder remains authoritative.

Kyven records only verified files in the input inventory. After cancellation, click **Cache Frames**
to reuse completed inputs. If you interrupted an upstream edit refresh, run **Refresh Frames** on the
remaining changed frames. Existing nodes get controls through the normal node upgrade action.

DLSS packs Source RGB/alpha, selected motion components, depth and the active input mask
into `_kyven_work/inputs/input.<frame>.exr`. The server decodes that file once per request
and shares its channels across the guide readers. Motion/depth channel selections and
guide connections invalidate this snapshot; reconstruction settings such as Intensity reuse it.
Only needed channels are exported, without half-float conversion or lossy compression.
Existing DLSS nodes receive the new internal graph on reopen or Upgrade Selected DLSS Node.
Older separate snapshots are rebuilt in the new format on the next preparation; older files
are retained. Public result sequences and Source alpha/AOV preservation are unchanged.


### Hover help

Hover over a control for its effect and dependencies. For initial values and menu choices by node, see the [Nuke control reference](NODE_CONTROLS.md).
