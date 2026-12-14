# Generative Fill

[Documentation home](README.md) · [Visual guide](NODES.md#generative-fill) ·
[Nuke workflow](NUKE.md) · [Troubleshooting](TROUBLESHOOTING.md)

**Kyven Generative Fill edits a masked region or the whole Source using a text instruction.** Remove,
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
| **[MOSS AnyPaint INT8](MOSS_FILL.md)** | Factory default, 512 px, 8 steps | 1024 px | Separate Roto mask, clean reference, DMD2, live soft edges |
| **Mage-Flow Edit Turbo Q6** | 512 px, 4 steps | 2048 px | Private native worker with continuous latent alpha |
| **FLUX.2 Klein 4B Q4 + LanPaint** | Alternative; 512 px, 4 steps | 1024 px | Private Torch/Diffusers/LanPaint worker; live Lab Color Match and edge feather in Nuke |

**Set as Default** in Model Manager affects new nodes. Existing nodes retain their
Mage and FLUX selections. Existing FLUX Base nodes retain a Legacy entry
and their caches. Upgrading a Qwen Edit or unfinished Z-Image Fun Inpaint
node selects AnyPaint and requires a Mask before the next generation.

## First use

1. Create **Generative Fill**, select the model, then **Install / Repair Model**.
   Model Manager installs/verifies weights, required components and the private
   runtime. A private Python 3.12 is prepared if needed. **Install Required
   Components** installs dependencies only, without weights.
2. Connect the plate to **input 1, Source** and Roto to **input 0, Mask**.
   AnyPaint uses the alpha of the separate matte. Black protects the image.
   Any nonzero alpha selects the edit. The original soft edge controls the Nuke composite.
3. Choose **Operation**. **Remove** can run without text. It uses a verified local
   Big-LaMa model when available to estimate the background before MOSS samples
   the selection. Otherwise it uses an OpenCV estimate. For **Add**, **Replace**
   or **Modify**, describe the finished image, for example `a blue ceramic vase
   on a wooden table, natural daylight`. **Auto** interprets an instruction.
   The worker converts Russian prompts locally. **Improve Prompt** is optional.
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

The MOSS AnyPaint bundle totals **14.36 GB** before Python dependencies.
It contains MOSS Image Base INT8, Qwen3.5 text weights, the VAE and both adapters.
[Setup and mask behavior](MOSS_FILL.md)

### Edit the entire image after a local fill

Connect the first node's **Result** to **Source** on a second Generative Fill.
Choose **Mage** or **FLUX**, select **Edit Area → Full Frame**, enter the next instruction and click **Process
Current Frame**. The second model sees the edited RGB as its image reference and
samples the complete frame. It needs only Source. The first node's version
remains available for local edge and color adjustments. Refresh the second
node's input frames after changing that upstream result.

For terminal setup in `install.cmd`, choose **13** for MOSS, **14** for Mage or **12** for FLUX.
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

AnyPaint and Mage enable **Auto Crop Small Additions** in **auto** crop mode.
Choose **Add** in AnyPaint or start a prompt with “Add a small key” in **Auto**.
The node compares the longest side of the
selection with the longest side of the padded crop. At one quarter or less,
it centers a crop about 2.1 times the selection's longest side, keeps at least
64 source pixels of scene where available, and shifts the crop inside the image
at frame edges. Small crops can be enlarged to 512
model pixels, within the selected Processing Resolution. The artist alpha
still controls the composite. Turn the option off to give a small object
more scene context, for example when it needs a distant reflection.

**Show Model Context** outlines the crop on Source in the Nuke Viewer and shows its dimensions,
the planned model canvas and the AnyPaint or Mage reference limit. It outlines a distinct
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
MOSS AnyPaint and FLUX stop at 1024. Saved custom sizes remain available.
Changing resolution requires a new generation. New Nuke nodes start at 512.
The API starts at 512 for MOSS and 768 for Mage and FLUX.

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

The generation mask and result mask have different roles.

- **Model mask** controls sampling. AnyPaint hides selected pixels from its reference
  and restores the known background latents after every step. Maximum pooling
  keeps thin strokes selected. Mage uses continuous alpha in latent space.
  FLUX uses binary support with LanPaint.
- **Result mask:** input alpha, **Grow / Erode (px)**, **Mask Blur (px)**, then
  generated crop coverage. Both controls default to 0 and operate after generation.
  Positive grow expands, negative grow shrinks, and blur is ordinary Gaussian Blur.

The **RESULT MASK / AFTER GENERATION** block updates cached pixels live.
It cannot change the generation request or trigger inference. An empty input mask
returns Source without loading a model. Result preserves Source alpha and auxiliary
channels; RGB outside the final blend mask comes from live float Nuke Source.

Fractional alpha guides Mage sampling and also feathers the final
composite. Its effect on generated RGB is nonlinear. FLUX protects the original context by default.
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
helper can use the current crop and mask. MOSS and FLUX use Mage's Qwen vision helper
when the private Mage runtime and its verified model bundle are installed.
Otherwise each backend uses its own local text encoder.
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
[control reference](NODE_CONTROLS.md#generative-fill--moss-anypaint).

## Memory and recovery

This optional heavier workflow leaves the CPU/4 GB LaMa path available. Recorded
GPU qualification used RTX 4070 Laptop 8 GB / 32 GB RAM. Low Memory limits
the working side to 512 px. MOSS AnyPaint has no 4 GB GPU guarantee.

Text weights stay in system RAM. AnyPaint can transfer individual projections
to CUDA for text processing and streams image layers as needed. When
the runtime reports a memory limit and a smaller working canvas is available,
the default retries once and reports the reduced size. Mage retries at half the
requested side, bounded to 256–512 px. If the high-resolution detail pass runs out
of memory after the draft completes, it can return the draft. A second failure
returns a recoverable error. Cancel, timeout or unload terminates the private
worker. The render's `_kyven_work/worker.log` contains the native diagnostics.

## Measured qualification

The December 12 comparison predates AnyPaint. It used NukeX 16.0v4, an RTX 4070 Laptop with 8 GB
VRAM, 32 GB RAM, and the same 1024 × 540 street plate. Local edits used seed
42, 92 px of context, a 768 px processing limit and identical source mattes.
The jacket and lettering used the plate as photographed. For the color test,
a magenta cast was applied to the white car while retaining the clean plate
as ground truth. Median ΔE76 measures the D65 Lab distance from that plate
across the 4,756 most opaque pixels (alpha at least 250/255). Lower is closer.
The damaged input measured 38.73. The models saw only the damaged input.

On the jacket, changing the retired Qwen editor's maximum alpha from 255 to 64 kept the same
nonzero support, prompt, seed and 416 × 416 canvas. In the fully selected
interior of the original matte, the mean absolute difference between the
**raw generated patch** and the source fell from 47.64 to 1.39 sRGB levels
on a 0–255 scale. 99.74% of those predicted pixels differed between the two
runs. Final compositing and Lab matching were excluded from that measurement.

To check protected colors, Source and Result were rendered through Nuke to
32-bit float EXRs in working space. Every protected RGB sample matched for
the jacket, sign and car edits with neutral edge controls. The service's PNG
result also matched the exported input outside the artist matte. Independently
writing the two Nuke branches as 8-bit PNGs produced differences of up to one
code value on this plate.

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

For Mage set `fill.mage_focus_small_additions` to `true` to enable the smaller crop.
AnyPaint enables it by default. Set `fill.focus_small_additions` to `false` to
keep the full padded crop when adding a small object.

Request/API model fallback remains distilled FLUX if no model is specified; it
does not read Nuke's saved model default. HTTP routes are
`POST /v1/jobs/generative-fill` and `POST /v1/jobs/prompt-enhance`, with standard
job polling/cancellation. `kyven prompt-enhance --prompt "a blue vase" --models-dir models`
improves text; `--system-prompt instructions.txt` supplies a custom instruction.

Use `"model_id": "moss-anypaint-int8"` and supply Source, Mask and Output as
absolute paths. The API defaults to eight steps, alpha mode and a 512 px limit.
Use `"mask_channel": "alpha"` for an RGBA matte or `"luminance"` for a grayscale
mask. For promptless removal use `"fill": {"operation": "remove"}`.
Mage and FLUX allow `"mask_mode": "full_frame"` without a mask path.

## Licensing and updates

[MOSS AnyPaint](MOSS_FILL.md) uses Apache-2.0 weights and a separate GPL-3.0
worker. Keep all notices and observe the worker's source distribution terms
when shipping a prepared installation. FLUX uses [LanPaint](https://github.com/scraed/LanPaint).

The published FLUX.2 Klein **4B** weights allow commercial use under Apache-2.0.
The Klein **9B** weights and Qwen-Image **2.1** have non-commercial public
licenses. Commercial deployment with those weights requires separate permission.
[Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) · [Klein 9B license](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) · [Qwen-Image 2.1 license](https://github.com/QwenLM/Qwen-Image-2.1/blob/main/LICENSE)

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
Base appears only on existing legacy nodes. Early Z-Image LanPaint IDs
migrate to distilled Klein, invalidating old inference identity without deleting
renders. Follow WAFT's separate update procedure for that standalone plugin.

Process Frame Range evaluates animated settings on each output frame, including the prompt, seed,
mask expansion, context padding, mask overlap, inference steps and Manual ROI. The playhead can stay in place.
