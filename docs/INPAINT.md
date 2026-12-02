# Kyven Inpaint

[Documentation home](README.md) · [Nuke workflow](NUKE.md) · [Models](MODELS.md) ·
[Troubleshooting](TROUBLESHOOTING.md)

Kyven Inpaint removes masked content from a Source image and reconstructs the background inside a
Processing ROI. It is designed for paint and clean-up work: the model sees only the useful crop,
while Kyven restores the result to the untouched full input format.

![Inpaint before and after on a single frame](images/demos/inpaint.gif)

[Watch MP4 · 1024 × 540](images/demos/inpaint.mp4)

[View the full reference board](images/nodes/inpaint.png)

*Actual Big-LaMa Native removal. [Raw images and settings](EXAMPLES.md#inpaint) ·
[Input/settings/result walkthrough](NODES.md#inpaint) ·
[Captured Nuke controls](NODE_CONTROLS.md#inpaint).*

## On this page

- [Quick start](#quick-start)
- [Nuke graph](#nuke-graph)
- [Choosing a model](#choosing-a-model)
- [Processing ROI](#processing-roi)
- [Model mask and compositing](#model-mask-and-compositing)
- [Processing modes](#processing-modes)
- [Outputs](#outputs)
- [Cache](#cache)

## Quick start

1. Connect Source and a removal Mask as shown below. White marks the area to replace.
2. Choose an installed model, Cache Folder, Inpaint Name and Version.
3. Enable **Preview Model Mask** to inspect the actual model mask; adjust preprocessing and ROI as needed, then turn preview off.
4. Press **Process Current Frame**, inspect Result and adjust the mask or edge controls. Process a range after the test frame looks right.

Hover over controls for English help. After upstream changes, use **Refresh Frames** for the affected input scope before processing again; see [input preparation](NUKE.md#input-preparation-and-processing).

## Nuke graph

```text
Source --------------------------> Kyven Inpaint (input 1, left)
Paint / Segment mask -----------> Kyven Inpaint (input 0, right)
```

Input 1 supplies Source RGB. Input 0 defines pixels to remove and supplies the mask used by mask-alpha output modes.
The connector labels are the safest guide: Source is on the left and Mask is on the right.
Mask always reads **alpha**; the channel selector is removed from the interface, including
upgraded nodes. Copy an RGB-only mask into alpha upstream. Use **Invert Input Mask** when the
mask convention is reversed.

## Choosing a model

| Model | Best for | Resolution behavior | Hardware |
| --- | --- | --- | --- |
| **LaMa ONNX Fast** | Live preview, small objects, CPU systems | Letterboxes the ROI into 512 × 512 | CPU; no GPU required |
| **Big-LaMa Native** | Large repairs and fine background texture | Keeps native ROI detail; pads only to a multiple of 8 | CPU or 4 GB+ GPU |

Start with LaMa ONNX while positioning the mask and ROI. Switch to Big-LaMa Native when a large ROI
loses visible texture detail at the fast model's fixed input size.
The factory new-node selection is Big-LaMa Native; Model Manager's **Set as
Default** can change it. The fast-model suggestion above is a preview workflow.

### Input Colorspace

**Input Colorspace** is the same native Nuke colorspace selector and conversion layout used by
Cattery LaMa. It defaults to **Linear**. Before inference, a Colorspace node converts from the
selected input space to `sRGB`; after inference, a second Colorspace converts from `sRGB` back to
the selected space. The intervening Write and Reads are raw so they cannot apply a second transform.

This is Nuke's native **Colorspace** transfer menu, including gamma, log and
camera-transfer choices. The visible **Linear** item is stored internally as
`RGB`; the control reference records both. This selector is not a full OCIO
working-space/gamut transform. Convert wide-gamut footage appropriately upstream
when required by the shot's color pipeline.

Changing this setting requires reprocessing the frame or range. Existing cached Result and Patch
files were created with the previous transfer and must not be reused for comparison.

### Big-LaMa Refined

When Big-LaMa Native is selected, **Quality Mode** offers `Standard` and `Refined`. Refined is not a
third model: it reuses the installed `big-lama.pt` and optimizes the generator's internal features
from a coarse image pyramid back to native ROI resolution. It adds no model download.

| Control | Default | Effect |
| --- | ---: | --- |
| **Refinement Steps** | 15 | Optimization iterations at each higher-resolution scale |
| **Refinement Strength** | 1.0 | Learning-rate multiplier; reduce it if refinement over-corrects texture |
| **Refinement Scales** | 3 | Number of coarse-to-native pyramid levels, where the ROI is large enough |

Refined is intended for final-quality stills or selected hero frames. It is much slower than
Standard, particularly on CPU, and uses gradients during inference. On an 8 GB GPU, use Auto ROI
and keep the crop close to the repair. Kyven refuses a crop that exceeds the selected Memory
Profile's refinement budget instead of allowing a worker crash; reduce the ROI or use Standard.
Cancellation and progress reporting remain active during every refinement iteration.

## Processing ROI

| Crop Mode | Behavior |
| --- | --- |
| **Auto** | Finds mask bounds and adds Context Padding; default |
| **Manual** | Uses the animatable Viewer ROI supplied by the artist |
| **Full** | Sends the complete input format to the provider |

The ROI is an optimization crop, not a visible output crop. Kyven translates the mask into crop
coordinates, processes it, and pastes the result back into the original full-size frame.

For video, animate Manual ROI only when necessary. Auto ROI follows the mask independently on every
frame, which is convenient but may vary the context seen by a frame-independent model.

## Model mask and compositing

| Control | Default | Purpose |
| --- | ---: | --- |
| **Threshold** | 0 | Matches Cattery's `alpha > 0` binary-mask rule |
| **Model Mask Grow** | 0 px | Optional expansion or erosion after thresholding |
| **Edge Color Match** | 0 | Optional Kyven-only boundary correction; disabled for Cattery parity |
| **Result Edge Softness** | 0 px | Optional inward feather; disabled for Cattery parity |

Threshold affects only gray pixels. A mask containing only pure black and white looks identical at
every threshold between those two values. Lower Threshold includes more gray pixels; higher
Threshold includes fewer. Model Mask Grow then expands or erodes that binary area.

**Preview Model Mask** temporarily overrides the node output with the exact binary mask sent to
LaMa. This is a native Nuke branch, so Threshold, Invert, and Model Mask Grow update immediately
without a preview export, server request, or LaMa run. The same branch is exported for processing,
so the displayed mask and the model input cannot drift apart. The Output menu deliberately does not
repeat this temporary preview option.

`Preprocess Input Mask` is enabled by default. In this mode Invert, Threshold, and Model Mask Grow
prepare both the model input and the Result composite. Disable preprocessing to bypass Invert,
Threshold, and Grow; the original input mask is then used for compositing while LaMa still performs
its mandatory binary conversion. Result Edge Softness is bypassed in this mode so the original soft
mask remains exact. With preprocessing enabled, Result Edge Softness never expands outside the mask
and does not alter Preview Model Mask or the alpha in Result + Mask Alpha / Result Premult. For fully
custom edge treatment, set it to 0, select **Generated Patch**, and combine it with Source using
ordinary Nuke mask-processing nodes and Merge.

## Processing modes

- **Live Current Frame** follows timeline and relevant control changes asynchronously.
- **Process Current Frame** renders one explicit cached result.
- **Process Frame Range** exports the selected range, then queues frames sequentially.
- **Cancel** stops queued work cooperatively.

Both LaMa providers are frame-independent. A rendered sequence may show flicker or texture swimming
when the background changes significantly. Temporal inpainting is future work, not hidden post-
stabilization in the current node.

## Outputs

| Output | Result |
| --- | --- |
| **Result** | Final reconstructed RGB with opaque alpha; default |
| **Result + Mask Alpha** | Final RGB carrying the effective Inpaint mask in alpha |
| **Result Premult** | Result + Mask Alpha after Premult |
| **Generated Patch** | Full-format RGB rebuilt in Nuke from the live Source, with returned generated pixels only inside the binary model mask; use its alpha for an external Merge |
| **Difference** | Absolute change between Result and Source |
| **Source** | Unchanged bypass |

## Cache

New Inpaint nodes use three artist fields: **Cache Folder**, **Inpaint Name**, and **Version**.
The version root contains only the public result sequence
`<Inpaint Name>_<Version>.%04d.png` and `_kyven_work/`. Source exports are stored under
`_kyven_work/source/`; masks, generated patches, manifests, and other implementation files remain
inside `_kyven_work/`. Current Frame and Frame Range share the same public sequence. Changing any
of the three fields reconnects an existing matching sequence.

The work directory stores exported inputs, the exact `inpaint_model_mask.%04d.png` seen in
preview, the full-format `inpaint_patch.%04d.png`, and its effective Inpaint mask. Two nodes using
the same Folder, Inpaint Name, and Version intentionally share and may overwrite the same result.
Legacy Inpaint nodes retain their existing isolated UUID cache.

- **Create Result Read** creates a normal Nuke Read for the cached frame or sequence.
- **Delete Node Cache** removes the selected Name/Version cache after confirmation; other nodes sharing it are also affected.
- **Delete All Kyven Cache** remains available only for legacy isolated caches.

After updating Kyven, select an existing Inpaint Group and choose
`Kyven > Upgrade Selected Inpaint Node`. The current Cache controls are added without changing the
node UUID or deleting an existing result. The upgrade also adds **Input Colorspace**; delete the old
node cache and reprocess when changing the color mode.

## Related documentation

- [Nuke workflow and shared controls](NUKE.md)
- [Model selection and licensing](MODELS.md)
- [Portable installation](INSTALLATION.md)
- [Troubleshooting](TROUBLESHOOTING.md)
