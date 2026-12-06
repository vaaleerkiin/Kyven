# Generative Fill

[Documentation home](README.md) · [Visual guide](NODES.md#generative-fill) ·
[Nuke workflow](NUKE.md) · [Troubleshooting](TROUBLESHOOTING.md)

**Kyven Generative Fill edits a masked region using a text instruction.** Remove,
add, replace or modify content with **Nodes > Kyven > Generative Fill**. The native
Nuke Group sends Source and Mask to a separate local worker. No ComfyUI or hosted
inference service is required.

![Generative-Fill before and after on a single frame](images/demos/generative-fill.gif)

[Watch MP4 · 1024 × 540](images/demos/generative-fill.mp4)

[View the full reference board](images/nodes/generative-fill.png)

*Actual Mage-Flow Edit Turbo Q6 generation. [Raw images and settings](EXAMPLES.md#generative-fill).*

For masked edits that use neighboring frames, see [MiniMax H3 Inpaint](MINIMAX_INPAINT.md).

## Choose a backend

| Model | New-node settings | Processing Resolution limit | Runtime / edges |
| --- | --- | --- | --- |
| **Mage-Flow Edit Turbo Q6** | Factory default; 512 px, 4 steps | 2048 px | Private native worker; live Lab Color Match and edge feather in Nuke |
| **FLUX.2 Klein 4B Q4 + LanPaint** | Alternative; 512 px, 4 steps | 1024 px | Private Torch/Diffusers/LanPaint worker; live Lab Color Match and edge feather in Nuke |

**Set as Default** in Model Manager affects new nodes. Existing nodes retain their
selection. FLUX Base is retired from fresh nodes and normal model selection;
existing Base nodes retain a Legacy entry and their caches. Mage hides LanPaint,
VAE tile and Base-only controls. MOSS is retired
from normal selection; its catalog entry remains for managing existing installs.
[MOSS notes](MOSS_FILL.md) cover that experimental backend.

## First use

1. Create **Generative Fill**, select the model, then **Install / Repair Model**.
   Model Manager installs/verifies weights, required components and the private
   runtime. A private Python 3.12 is prepared if needed. **Install Required
   Components** installs dependencies only, without weights.
2. Connect Source to **input 1, Source** (left), edit Mask to **input 0, Mask**
   (right). Mask reads **alpha**, not RGB: white selects edits, black protects
   Source, fractional alpha controls the final blend.
3. Enter Prompt, for example `Remove the vase and continue the wall and floor`.
   English and Russian work; non-Latin image prompts are translated locally.
   **Improve Prompt** and **Restore Original** are optional text actions.
4. Set **Cache Folder**, **Cache Name** and **Version**. Start with **Processing
   Resolution 512**, then **Process Current Frame**.
5. Inspect **Result**, **Difference** and the mask edge. Change seed, instruction,
   mask or context and generate again.
6. For a sequence, switch **Frame Scope** to **Frame Range**. Choose **Global**
   for project bounds, **Input** for the Source range, or **Custom** for a test
   interval. Click **Process Frame Range** and review the edit in motion.

Mage's verified download is about 7.69 GB, plus extracted runtime/Python files;
allow roughly 12 GB for the bundle/executables, plus packages. Installing Mage
alone does not install PyTorch, SAM or FLUX. The distilled FLUX bundle is about
10.83 GB and uses a separate environment. Artifacts are revision-pinned and
size/SHA-256 verified.

For terminal setup, choose **14** for Mage or **12** for FLUX in `install.cmd`.
You can also run `install.cmd -Model mage-flow-edit-turbo-q6` or
`install.cmd -Model flux2-klein-4b-q4-lanpaint`.

## Crop and processing resolution

**Crop Mode = auto** finds the effective mask bounds, adds **Context Padding**
(256 source pixels by default) and clips to Source. **manual** uses the Viewer
ROI. **full** uses the whole frame. Auto crops before mask growth and color
matching, so a small mask stays a small inference job even on a large canvas.
Nuke aligns a smaller mask format to Source coordinates without rescaling it.
**Processing Resolution** caps the crop with aspect-preserving resizing and
padding. Downsampling keeps single-pixel mask details selected for inference.
The patch is scaled back to its original position in the full Source format.

Mage enables **Auto Crop Small Additions** in **auto** mode. For an explicit
addition such as “Add a small key”, it compares the longest side of the
selection with the longest side of the padded crop. At one quarter or less,
Mage centers a crop about 2.1 times the selection's longest side, keeps at least
64 source pixels of scene where available, and shifts the crop inside the image
at frame edges. Small crops can be enlarged to 512
model pixels, within the selected Processing Resolution. The artist alpha
still controls the composite. Turn the option off to give a small object
more scene context, for example when it needs a distant reflection.

**Show Model Context** outlines the crop on Source in the Nuke Viewer and shows its dimensions,
the planned model canvas and, for Mage, the reference limit. It outlines a distinct
detail crop in orange when one is planned. It uses the same cached
inputs as Generate and runs without loading a model. Refresh Frames after
upstream edits, then run the preview again. Turn the checkbox off to restore
the previous Viewer input. The Group output stays on the composite while the
preview is active. The output bounding box follows Source when result Grow or Blur extends the mask.

Start at 512. More context can help continuation, but a larger crop at the same
working side reduces detail per source pixel. Mage supports up to 2048 and caps
its reference image at 768 pixels on the long side. Above 1024 for Mage or 768 for
FLUX, **Auto High-Res Detail Pass** makes a 768 px draft over the whole selected
context for broad removals, then refines matching texture near the mask. Thin and scattered masks,
replacements, additions and recolors use one pass. Disable the pass in
**Processing ROI / Model Crop** to use one pass at every resolution. Use
**Detail Strength** in the same section to control the second pass. FLUX reuses
the encoded prompt across both passes and keeps the draft if refinement runs
out of VRAM with retry enabled.
Mage's dropdown offers 256 (preview), 512, 768, 1024, 1280, 1536, 1792 and 2048;
FLUX stops at 1024. Saved custom sizes remain available. Changing resolution needs
new generation. CLI/API defaults to 768; new Nuke nodes start at 512.

## Artist permission, sampling mask and edges

For FLUX removals where a cable, wall edge or texture changes direction at the
mask, enable **Model and Performance → Reconstruct Background First** and generate
again. Install **Big-LaMa Native** in Model Manager first. It estimates the hidden
background on CPU from the surrounding crop. FLUX sees the recovered background
and samples the interior, with a gradual transition back to the estimate near the
edge. The option starts off. Compare the two results at the same seed, especially
where multiple plausible structures cross the mask.

To furnish a room, paint the places where the objects and their contact shadows
can appear. Keep each object and its entire outline inside the mask. For two
objects on one wall, a continuous area from the wall down to the floor gives the
model room to place both. For precise placement, use one local fill per object.
Try `Add a sofa against the back wall and a framed painting above it.` To remove a
person in the same pass, also cover the silhouette and start with `Remove the
person and add ...`. Both instructions use the normal edit path, even when
**Reconstruct Background First** is checked. Increase **Context Padding** if the
model crop omits the floor or the wall around the selection.

If strands of hair or a subject's shadow survive, view the upstream alpha over
Source. Extend that alpha to cover the surviving pixels, then use **Refresh Frames**
and generate again. **Mask Blur** and **Grow / Erode** in the result section only
adjust how Nuke composites the available patch.

Both models keep generation and compositing separate:

- **Model mask:** input alpha, optionally inverted in **Advanced**,
  exported as a binary mask. Crop and working-resolution
  resampling happen in the worker; result controls do not change this mask.
- **Result mask:** input alpha, **Grow / Erode (px)**, **Mask Blur (px)**, then
  generated crop coverage. Both controls default to 0 and operate after generation.
  Positive grow expands, negative grow shrinks, and blur is ordinary Gaussian Blur.

The **RESULT MASK / AFTER GENERATION** block updates cached pixels live.
It cannot change the generation request or trigger inference. An empty input mask
returns Source without loading a model. Result preserves Source alpha and auxiliary
channels; RGB outside the final blend mask comes from live float Nuke Source.

Mage samples any nonzero alpha. FLUX protects the original context by default.
Enable **Expand Sampling Mask** in Advanced to use **Model Mask Grow** and
**Generation Overlap** for inference. Generate existing FLUX nodes once to create the
paired native patches for live controls. Legacy caches remain readable.

## Color and boundary matching

**Color Matching** offers **Lab** and **Off**. After one generation,
**Color Match Strength**, **Match Luminance**, **Match Chroma** and **Grow / Erode** and **Mask Blur** update cached pixels directly in Nuke. Preview Blend Mask displays the
actual final blend alpha. No diffusion, worker request or cache rewrite occurs while
tuning these controls. The clean-context fit excludes the masked Source subject.
For a new object with a requested color, start with **Lab** and adjust **Match
Luminance** for brightness and contrast. Lower **Match Chroma** if the fit changes
the desired hue. Include room lighting and the contact surface in the model crop
so the generation can place highlights and shadows.
For FLUX removals, both color modes join a narrow inward band to the Source using
local gradients. This preserves the artist alpha and the generated interior.
The FLUX patch carries the sampled region in its coverage channel, so increasing
Grow or Blur cannot expose decoded pixels outside that region.

Use Match Luminance 0 with Match Chroma above 0 to match color while retaining
generated brightness. Off or strength 0 compares the generated color. The fit uses Reinhard mean and standard deviation transfer in D65 Lab. For
removals with suitable nearby context, it compares generated samples just inside
the matte with Source just outside it. The correction fades away from the seam.
With insufficient clean context, the patch keeps its generated colors.
[Lab implementation reference](https://github.com/Strix-3D/ComfyUI-DLSS5-Enhancer-v15/blob/main/nodes.py)
Legacy CLI requests retain worker color matching and Seamless Blend.

## Outputs and cache

Output switching does not rerun generation.

| Output | Result |
| --- | --- |
| **Result** | Edited RGB with Source alpha and auxiliary channels; default |
| **Result + Mask Alpha** | Edited RGB with result permission alpha |
| **Result Premult** | Result + Mask Alpha with RGB premultiplied |
| **Generated Patch** | Full-format replacement RGB with permission alpha for external compositing |
| **Difference** | Absolute RGB change compared with Source |
| **Source** | Source bypass |

Generation caches RGB as 8-bit sRGB PNG. The default **Input Colorspace**
follows the project working space, including ACES gamut conversion, and the
generated RGB returns to that space. Select a built-in encoding such as Rec.709
when the incoming pixels are explicitly encoded. Missing OCIO transforms use
the native fallback. Protected live Source retains its original Nuke precision.
The generated area has the range of the 8-bit cache.
Generate once to refresh existing nodes and their input snapshots. Use
**Upgrade Selected Generative Fill Node** to repair the graph for already cached results.
Use a normal Nuke Write on the Group to save its final color-managed output and
preserved channels rather than treating a cached PNG as a complete float/AOV render.

Public results are `<Cache Folder>/<Cache Name>/<Version>/<Cache Name>_<Version>.%04d.png`.
Private inputs, masks, patches and manifests remain under `_kyven_work/`.
**Create Result Read** opens the cache before live look adjustments;
Write the Group to save the selected Lab/edge look. **Refresh Frames** after upstream edits,
then Generate again. Cache identity includes inputs, prompt, seed, crop, solver
settings and pinned model. Range frames are generated independently; there is no
temporal consistency. Live generation is hidden and off.

## Prompt improvement and advanced controls

The selected backend's local Qwen helper improves text and translates prompts.
**Improve Prompt** changes text, not image pixels; generate afterward.
**Restore Original** restores text kept before the last successful improvement.
Late replies preserve newer artist edits. With Source and Mask connected, the
helper can use the current crop and mask. FLUX uses Mage's Qwen vision helper
when the private Mage runtime and its verified model bundle are installed.
If either is missing, FLUX stays loaded and improves the prompt with its local text helper.
Automatic translation during generation records its text in **Last Improved
Prompt**. The editable prompt stays stable so repeating generation can reuse
the same cache. If Mage's translation helper fails, generation uses the original
instruction and reports it in the node status.

Advanced contains System Prompt, token limit, temperature, top-p, prompt timeout,
reset and last improved text. These affect prompt improvement. Diffusion Steps,
generation timeout, OOM retry and memory profile affect image generation. The timeout applies to
the worker and excludes time spent waiting in the server queue. FLUX
also exposes LanPaint solver settings and VAE Tile Size; Base exposes Base Guidance.
Distilled Klein guidance stays fixed at 1. See the
[control reference](NODE_CONTROLS.md#generative-fill--mage).

## Memory and recovery

This optional heavier workflow leaves the CPU/4 GB LaMa path available. Recorded
GPU qualification used RTX 4070 Laptop 8 GB / 32 GB RAM. CPU inference is selectable,
but a lightweight CPU smoke test is not a full-size quality/performance benchmark.

Qwen text encoding runs on CPU and image stages use staged GPU execution. When
the runtime reports a memory limit and a smaller working canvas is available,
the default retries once and reports the reduced size. Mage retries at half the
requested side, bounded to 256–512 px. If the high-resolution detail pass runs out
of memory after the draft completes, it can return the draft. A second failure
returns a recoverable error. Cancel, timeout or unload terminates
the private worker; successful workers stay resident. Logs are under
`.runtime/mage-fill/` or `.runtime/generative-fill/` for the selected backend.

## Measured qualification

Six tasks on one street frame with two seeds
each, at a maximum 512-pixel crop side, gave median image-generation times of
12.35 s for Mage and 30.96 s for distilled FLUX. These compare complete backends,
not equalized kernels; device memory measurements include other applications.

Earlier FLUX runs (2026-11-24, RTX 4070 Laptop 8 GB / 32 GB RAM) on a 2048 × 1080
street image verified removal, addition and replacement at four diffusion/two
thinking steps. Working canvases were 688 × 768 or 736 × 544. GPU generation with
precomputed English embeddings took 30.2–37.2 s and 3.17–3.29 GiB peak Torch
allocation; full cold requests took longer. Source bytes outside each mask were
unchanged. A separate Base 20-step/CFG-4 removal took 175.56 s at 2.91 GiB peak,
but changed background text and geometry. These are recorded examples, not a
quality guarantee or a fresh comparison at today's 512-pixel Nuke default.

Native Nuke graph checks also covered cached patches, HDR/negative Source values,
alpha, masks, alignment and reopen without invoking full image inference.

A fresh Mage installation in a path containing spaces and Cyrillic reused the
verified weights and completed a masked generation without PyTorch. Terminal
Nuke 16 checks covered authenticated generation, script save/reopen and a PNG
render. Four cached patch looks rendered in 0.22–0.25 s each, including PNG output.

Run a local stills suite with
`python scripts/benchmark_generative_fill.py --suite cases.json --output-dir outputs --device cuda`.
The manifest is an array of cases. Each case declares `name`, `source`,
`mask`, and `fill` (including `prompt`). Optional fields include
`reference` for the clean plate, `context_padding` and `crop_mode`.
Set `enhance` to `text` or `image` to run Improve Prompt before generation.
Reports include the returned wording and whether the helper used the image.
File paths resolve relative to the manifest. Each report records the planned
crop, actual inference sizes, exact preservation outside the mask, and RGB
and texture error against the clean plate when provided. Review the rendered
frames to assess continuity, readability, and whether the edit follows the prompt.

## CLI and API

`kyven generative-fill --request request.json --models-dir models` accepts absolute
paths, crop/mask settings, a model ID and a `fill` settings object:

```json
{
  "source": "D:/shot/source.png",
  "mask": "D:/shot/mask.png",
  "output": "D:/shot/fill.png",
  "model_id": "mage-flow-edit-turbo-q6",
  "context_padding": 256,
  "mask_grow": 0,
  "edge_softness": 4,
  "fill": {"prompt": "Add a blue ceramic vase", "seed": 42, "working_size": 512,
           "mage_focus_small_additions": true}
}
```

Existing API requests use their original crop. Set `fill.mage_focus_small_additions`
to `true` for the Nuke Auto Crop Small Additions behavior.

Request/API model fallback remains distilled FLUX if no model is specified; it
does not read Nuke's saved model default. HTTP routes are
`POST /v1/jobs/generative-fill` and `POST /v1/jobs/prompt-enhance`, with standard
job polling/cancellation. `kyven prompt-enhance --prompt "a blue vase" --models-dir models`
improves text; `--system-prompt instructions.txt` supplies a custom instruction.

## Licensing and updates

Mage/Q6 conversion, stable-diffusion.cpp and llama.cpp are MIT; Qwen3-VL is
Apache-2.0. CUDA redistributables retain NVIDIA's terms. Mage does not import
LanPaint or the GPL FLUX worker.

FLUX Klein/Qwen/VAE weights are Apache-2.0. LanPaint, its pipeline and the separate
FLUX worker are GPL-3.0; preserve notices and corresponding source when distributing.
The Nuke adapter and IPC client remain Apache-2.0. See
[notices](../THIRD_PARTY_NOTICES.md) and [ADR 0009](adr/0009-generative-fill.md).

Restart Nuke and the server after updating. Select a saved Fill Group
and use **Upgrade Selected Generative Fill Node**, then generate once to prepare
the live Lab/edge patches. Existing FLUX/Base selections and rendered caches remain;
Base appears only on existing legacy nodes. Early Z-Image IDs
migrate to distilled Klein, invalidating old inference identity without deleting
renders. Follow WAFT's separate update procedure for that standalone plugin.

Process Frame Range evaluates animated settings on each output frame, including the prompt, seed,
mask expansion, context padding, mask overlap, inference steps and Manual ROI. The playhead can stay in place.
