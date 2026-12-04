# LTX Clean Plate

**Kyven → LTX → Clean Plate** removes a masked subject with the LTX Clean Plate adapter. Connect the clip to **Source** and the object matte to **Mask**. Click **Process Current Frame** for one frame or **Process Frame Range** for a shot. Both buttons use the same model. You can leave **Empty Scene** blank. Choose **Output → Source** to compare the result with the input.

White covers what should disappear, including motion blur, contact shadows and any reflections you want to remove. Feather onto clean surroundings. Black preserves the source exactly. A connected **Mask** controls the full RGB edit, including pixels where Source alpha is zero. With Mask disconnected, the node uses Source alpha. The output A channel carries the original Source alpha. To inspect the removal matte, view the Mask input in Nuke. **Refresh Frames** picks up upstream pixel edits.

Results depend on the shot. Play the removal and look along the moving silhouette for a halo or leftover shadow. Exact lettering, painted lines and hidden texture are easiest to recover when another frame shows them clearly.

Open **Guide** for the steps to remove an object, handle a moving shot or fix a leftover shadow. To add or replace an object, use **LTX Inpaint (Beta)**. For a LaMa fill, use the separate **Kyven → Inpaint** node. [Read the Guide text from the Nuke node](images/nodes/ltx-clean-plate-guide.png) · [LaMa Inpaint](INPAINT.md)

## Choose a method for the shot

| What the camera sees | Start with | What to check |
|---|---|---|
| A still image, a wire on a wall or a cup on a desk | **Process Current Frame** | LTX fills the hidden area. Inspect straight edges, texture and the shadow. |
| A slight pan or handheld drift, with a cup covering the same area throughout | **Process Frame Range** with a mask that follows the cup | Play the shot and check the grain and edges against the table. |
| A person walks past, or someone lifts the cup and the table becomes visible | Include the uncovered frames and keep **Match Source Plate** at 1 | Kyven can recover photographed grain, curb or markings from those frames. Leave the mask black where the object has left. |
| A hand passes in front of the item you want to erase | Cut the hand out of the removal matte | Keep the hand and its blurred edge outside the edit where they cross the item. |
| A large camera move separates a near railing from a distant wall | Process the range and inspect straight edges in motion | If the two depths slide against each other, split the matte by surface and align a clean reference to each plane. |
| The hidden background moves independently, such as rippling water or blowing fabric | Describe the background in **Empty Scene** | Try “small ripples moving left across dark water.” Review the motion across the range. |
| Exact lettering or a unique pattern is hidden throughout | Use a photographed clean reference from another take and align it in Nuke | A generated fill can suggest plausible detail. Exact letters and patterns need a reference. |
| An object should change or a new object should appear | **LTX → Inpaint (Beta)** | Mask the edit and describe the desired object or material. Leave **Recover Background** at 0. |

LTX Clean Plate generates a background from the source RGB. **Empty Scene** accepts an optional description of the material, structure or movement behind the subject. Kyven uses the matte for cropping, source matching and compositing. [Single-frame comparison with Kyven Inpaint](EXAMPLES.md#single-frame-removal-with-only-a-mask)

**Crop to Input Alpha** is enabled on new nodes. It limits inference to one rectangle covering the moving mask over the selected range. **Context Padding** adds 128 source pixels on each side by default. Kyven composites at the original resolution in linear light.

You can see the current source resolution beside **Show Area**. Turn it on to see the range crop in the Viewer and read the crop and model image sizes. Small crops keep their native pixels. Larger crops scale down to fit **Working Long Edge** (1920 by default) and a 1088 px short edge. LTX adds grid padding and removes it before compositing. A completely empty mask passes the shot through without starting an inference worker.

**Temporal Window** defaults to 49 frames with 50% overlap. Choices include 105, 145 and 193 frames. **Custom** supports 9 to 993 frames in steps of eight. Longer windows need more GPU memory.

**Match Source Plate** defaults to **1**. On a range, Kyven follows the camera and builds a shared background from the selected frames. It uses exposed footage where available and the LTX fill where the background stays hidden. This helps doors, lettering and pavement hold still as the mask moves. If a car or another surface moves behind the mask, Kyven tracks its visible part separately and uses it where at least two uncovered frames agree. Near the mask edge, Kyven follows fine detail on moving surfaces. It uses nearby frames to carry a soft shadow across the background texture. Areas without a reliable match keep their frame's fill. On a single frame, Kyven matches the edges spatially. Set the control to **0** to see the original LTX generation. Changing the strength reuses that generation from cache.

The standard Windows installer supplies OpenCV for registration. If OpenCV is unavailable, Kyven uses spatial edge matching.

The node's **Status** shows the method and frame numbers. For a single-frame render, other frames show the source. If a render reports an error, open the node's **Cache Folder** and look under `<Plate Name>/<Version>/_kyven_work/<node ID>/last-job.json`. This file records the model, server job ID, output paths and any error reported while attaching the output in Nuke.

Older Nuke groups open with the same mask, prompt and render settings. If they show the message asking you to process again, click either process button to replace the previous fill with an LTX Clean Plate render. The earlier EXRs stay in the shot cache.

## Removing a runner

[![The original runner, the animated removal mask and the reconstructed parking lot](images/demos/ltx-pf0061/clean-plate.jpg)](images/demos/ltx-pf0061/clean-plate.mp4)

The runner crosses the curb, tree trunks and parking lines as the camera pans. The edit matte includes the moving hands, both shoes and the area of contact with the asphalt. The source-matched LTX result reveals the playground roof and parking stripe at frame 45.

[![Original plate, previous Clean Plate and source-matched result in motion](images/demos/ltx-pf0061/plate-match.webp)](images/demos/ltx-pf0061/plate-match.mp4)

[Play the matching comparison at source speed](images/demos/ltx-pf0061/plate-match.mp4) · [Watch the full 1920 × 1080 result](images/demos/ltx-pf0061/clean-plate-hd.mp4)

The moving penumbra extends beyond the runner’s shoes. The final input combines the body matte with a soft pavement matte. The shadow comparison holds the cleaned runner constant and toggles only the additional pavement coverage. The downloadable sequence contains one full-frame, alpha-only EXR for each frame 21–69. Connect a Nuke Read of this sequence to **Mask**. [Compare the cast shadow](images/demos/ltx-pf0061/cast-shadow.mp4) · [Download the Nuke matte](images/demos/ltx-pf0061/runner-and-shadow-matte.zip)

[Play the Clean Plate result](images/demos/ltx-pf0061/clean-plate.mp4) · [Play the same removal with LTX Inpaint (Beta)](images/demos/ltx-pf0061/remove.mp4) · [Capture settings](EXAMPLES.md#parking-lot-chase)

## Model Manager

**Model Manager…** opens **LTX Clean Plate**. The frame and range buttons both require this adapter for a masked edit.

To install LTX Clean Plate on a Windows x64 workstation with a compatible NVIDIA driver, open **Model Manager…**, paste a Hugging Face read token, and click **Install**. Leave **Existing weights folder** empty for a new installation. Kyven checks access to the required repositories and installs its own Python, CUDA PyTorch and LTX compute libraries. It downloads the missing weights to the Kyven models directory under `ltx/`. The button also accepts a token supplied to the server through `HF_TOKEN`.

If you already have weights, select their folder. Kyven reads matching files in place. A complete library needs no token. The three LTX tools reuse the same encoder, video VAE, worker and any matching transformer. Each tool has its own adapter. **Remove Selected** unlinks that tool and keeps the weights on disk.

**Transformer precision** selects the transformer for this tool. The sizes below are for that file on disk. The dialog also shows the total size of all missing weights.

| Choice | Transformer file | Render verification |
| --- | ---: | --- |
| INT8 ConvRot (default) | 21.5 GB | Used for the Nuke renders on this site |
| NVFP4 (4-bit) | 18.7 GB | File and installer selection checked. GPU render untested. |
| BF16 (16-bit) | 42.0 GB | File and installer selection checked. GPU render untested. |

Choose the same precision in multiple tools to share the file. Changing the selection takes effect when installation succeeds. The selector uses the distilled LTX 2.5 transformers. [Official transformer files](https://huggingface.co/Lightricks/LTX-2.5/tree/69ecadd4932572caf956135d41cbcdbd697aa442/diffusion_models)

**Manual Setup** opens automatically after an installation error. You can also select it yourself.

1. Follow **Model access** to sign in and request access if needed. Use **Download file** or **File page** for each missing file.
2. Click the folder next to the file and save it there with the exact filename shown. Under Kyven's models folder the four locations are `ltx/diffusion_models/`, `ltx/text_encoders/`, `ltx/vae/` and `ltx/loras/`.
3. Click **Verify Local Files**. Kyven checks the file sizes and SHA-256 hashes, prepares its private worker and registers the model. A fresh worker installation needs internet even when all weights are on disk.

The token is used for one installation. For a gated repository, request access on its model page with the same account. [Base weights](https://huggingface.co/Lightricks/LTX-2.5) · [Clean Plate adapter](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Clean-Plate) · [Hugging Face gated access](https://huggingface.co/docs/hub/models-gated)

For command-line setup with `HF_TOKEN` supplied to the server environment, run the commands below from Kyven.

```powershell
.\.venv\Scripts\kyven.exe ltx-clean-plate --install
.\.venv\Scripts\kyven.exe ltx-clean-plate --install --precision nvfp4
.\.venv\Scripts\kyven.exe ltx-clean-plate --status
```

## Server inputs and outputs

Submit an authenticated `POST /v1/jobs/ltx-clean-plate` request, or run `kyven ltx-clean-plate --request shot.json`. Source is a single-part, full-frame linear Rec.709 EXR sequence with HALF or FLOAT RGB. Provide a same-format mask EXR or grayscale PNG in Source coordinates. Omitting `mask_pattern` selects Source alpha. Nuke handles project working-space conversion.

```json
{
  "source_pattern": "D:/shot/source.%04d.exr",
  "mask_pattern": "D:/shot/roto.%04d.exr",
  "output_dir": "D:/shot/clean",
  "first_frame": 1001,
  "last_frame": 1049,
  "fps": 24,
  "fill_method": "ltx",
  "crop_mode": "auto",
  "context_padding": 128,
  "plate_match": 1.0
}
```

You can omit `fill_method` or set it to `ltx`. The server also accepts the old `auto` and `described` values and maps them to LTX Clean Plate. `crop_mode: "auto"` selects the mask bounds. The optional `prompt` describes the empty scene.

The result includes the adapter’s `model_id`, the full-resolution `output_pattern`, a binary `support_pattern`, the processing rectangle, and the temporal window count. The output EXR preserves Source alpha, auxiliary channels, format and HDR values outside the mask. Nuke uses the binary support to copy the already feathered RGB over the live Source, preserving the original pixels outside the edit even across color-space transforms. The default prompt and custom prompts use a cache keyed by encoder and text after their first use.
