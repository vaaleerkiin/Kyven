# LTX Clean Plate

**Kyven → LTX → Clean Plate** removes a masked subject. Connect the clip to **Source** and the object matte to **Mask**. For one frame, choose **LTX Clean Plate** and click **Process Current Frame**. New nodes start in this mode. You can leave **Empty Scene** blank. For a shot, use **Process Frame Range**. Choose **Output → Source** to compare the result with the input.

White covers what should disappear, including motion blur, contact shadows and any reflections you want to remove. Feather onto clean surroundings. Black preserves the source exactly. A disconnected Mask uses Source alpha. For opaque footage, connect a separate object matte. **Refresh Frames** picks up upstream pixel edits.

Results depend on the shot. Play the removal and look along the moving silhouette for a halo or leftover shadow. Exact lettering, painted lines and hidden texture are easiest to recover when another frame shows them clearly.

The tip under **Fill Method** tells you what to do next. Open **Guide** for the steps to remove an object, handle a moving shot or fix a leftover shadow. It also shows when to switch to **LTX Inpaint (Beta)** to add or replace an object. [Read the Guide text from the Nuke node](images/nodes/ltx-clean-plate-guide.png)

## Choose a method for the shot

| What the camera sees | Start with | What to check |
|---|---|---|
| A still image, a wire on a wall or a cup on a desk | **LTX Clean Plate**, current frame | LTX fills the hidden area. **Auto Remove** on the same frame uses Big-LaMa. Inspect straight edges, texture and the shadow. |
| A slight pan or handheld drift, with a cup covering the same area throughout | **Auto Remove**, frame range | Kyven aligns a repaired reference to the moving surface. Look for grain or edges sliding relative to the table. |
| A person walks past, or someone lifts the cup and the table becomes visible | **Auto Remove**, including the uncovered frames | Kyven can recover the photographed grain, curb or markings from those frames. An empty matte passes its original frame through. |
| A hand passes in front of the item you want to erase | **Auto Remove** with the hand cut out of the removal matte | Keep the hand and its blurred edge outside the edit where they cross the item. |
| A large camera move separates a near railing from a distant wall | Try **Auto Remove** and inspect straight edges in motion | If the two depths slide against each other, split the matte by surface and align a clean reference to each plane. |
| The hidden background moves independently, such as rippling water or blowing fabric | Try **Describe Background** | Describe the contents and motion inside the hole, for example “small ripples moving left across dark water.” Review the motion across the entire range. |
| Exact lettering or a unique pattern is hidden throughout | Use a photographed clean reference from another take and align it in Nuke | A generated fill can suggest plausible detail. Exact letters and patterns need a reference. |
| An object should change or a new object should appear | **LTX → Inpaint (Beta)** | Mask the edit and describe the desired object or material. Leave **Recover Background** at 0. |

**Auto Remove** estimates camera motion from visible pixels. It first tries a registered, unobstructed reference from the shot. Where a surface stays hidden, it uses Big-LaMa to paint a keyframe and projects that reference directly into later frames. It checks the exposed pixels around the edit before reusing a patch. A cut, loss of coverage or failed registration starts a new fill. Nearby unmasked samples from other frames can also restore parts of the matte. The completion status shows the number of inpainted keyframes and aligned frames.

**Describe Background** runs the mask-conditioned LTX Inpaint (Beta) adapter. Use **Empty Scene** for a short description of the material, structure or movement behind the subject. In the 17-frame cone test, a general removal instruction left a post on the lawn. A specific grass, curb and asphalt description cleared it. Lightricks also recommends describing the masked region to reduce unwanted duplicates. [Controlled motion comparison](EXAMPLES.md#slight-camera-motion) · [Lightricks prompting guide](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-In-Outpainting#prompting)

**LTX Clean Plate** selects the RGB-conditioned clean-plate adapter. Kyven applies the matte during source matching and compositing. Saved nodes keep their selected method. [Single-frame comparison against Big-LaMa](EXAMPLES.md#single-frame-removal-with-only-a-mask)

**Crop to Input Alpha** is enabled on new nodes. It limits inference to one rectangle covering the moving mask over the selected range. **Context Padding** adds 128 source pixels on each side by default. Kyven composites at the original resolution in linear light.

You can see the current source resolution beside **Show Area**. Turn it on to see the range crop in the Viewer and read the crop and model image sizes. Small crops keep their native pixels. Larger crops scale down to fit **Working Long Edge** (1920 by default) and a 1088 px short edge. The two LTX methods add grid padding and remove it before compositing. A completely empty mask passes the shot through without starting an inference worker.

For **Describe Background** and **LTX Clean Plate**, **Temporal Window** defaults to 49 frames with 50% overlap. Choices include 105, 145 and 193 frames. **Custom** supports 9 to 993 frames in steps of eight. Longer windows need more GPU memory. **Auto Remove** works without a temporal window.

The LTX methods expose **Match Source Plate**, default **1**. Kyven restores photographed texture where registered observations agree. A single-frame LTX request uses spatial edge matching. Set the control to **0** to see the underlying generation. Changing this strength reuses the LTX generation from cache. Auto Remove handles the matching internally.

The standard Windows installer supplies OpenCV for registration. Without OpenCV, Auto Remove fills individual masked frames, and the LTX methods use spatial edge matching.

The node's **Status** shows the method and frame numbers. For a single-frame render, other frames show the source. If a render reports an error, open the node's **Cache Folder** and look under `<Plate Name>/<Version>/_kyven_work/<node ID>/last-job.json`. This file records the model, server job ID, output paths and any error reported while attaching the output in Nuke.

## Removing a runner

[![The original runner, the animated removal mask and the reconstructed parking lot](images/demos/ltx-pf0061/clean-plate.jpg)](images/demos/ltx-pf0061/clean-plate.mp4)

The runner crosses the curb, tree trunks and parking lines as the camera pans. The edit matte includes the moving hands, both shoes and the area of contact with the asphalt. Auto Remove fills seven keyframes and tracks the other 42. Both Auto Remove and the source-matched LTX method reveal the playground roof and parking stripe at frame 45. [Watch both methods on the same 49 frames](images/demos/ltx-pf0061/runner-auto.mp4)

[![Original plate, previous Clean Plate and source-matched result in motion](images/demos/ltx-pf0061/plate-match.webp)](images/demos/ltx-pf0061/plate-match.mp4)

[Play the matching comparison at source speed](images/demos/ltx-pf0061/plate-match.mp4) · [Watch the full 1920 × 1080 result](images/demos/ltx-pf0061/clean-plate-hd.mp4)

The moving penumbra extends beyond the runner’s shoes. The final input combines the body matte with a soft pavement matte. The shadow comparison holds the cleaned runner constant and toggles only the additional pavement coverage. The downloadable sequence contains one full-frame, alpha-only EXR for each frame 21–69. Connect a Nuke Read of this sequence to **Mask**. [Compare the cast shadow](images/demos/ltx-pf0061/cast-shadow.mp4) · [Download the Nuke matte](images/demos/ltx-pf0061/runner-and-shadow-matte.zip)

[Play the Clean Plate result](images/demos/ltx-pf0061/clean-plate.mp4) · [Play the same removal with LTX Inpaint (Beta)](images/demos/ltx-pf0061/remove.mp4) · [Capture settings](EXAMPLES.md#parking-lot-chase)

## Model Manager

**Model Manager…** opens the model for the selected method. **Auto Remove** uses **Big-LaMa Native** when a fill is needed. **Describe Background** uses the **LTX Inpaint (Beta)** adapter. **LTX Clean Plate** uses the original **Clean Plate** adapter. A mask-only job can use an existing Big-LaMa installation independently of the LTX runtime. Processing a shot uses local weights.

To install either LTX method on a Windows x64 workstation with a compatible NVIDIA driver, open **Model Manager…**, paste a Hugging Face read token, and click **Install**. Leave **Existing weights folder** empty for a new installation. Kyven checks access to the required repositories and installs its own Python, CUDA PyTorch and LTX compute libraries. It downloads the missing weights to the Kyven models directory under `ltx/`. The button also accepts a token supplied to the server through `HF_TOKEN`.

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
.\.venv\Scripts\kyven.exe ltx-inpaint --install --precision nvfp4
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
  "fill_method": "auto",
  "crop_mode": "auto",
  "context_padding": 128,
  "plate_match": 1.0
}
```

Set `fill_method` to `auto` for tracked mask-only removal, `described` for mask-conditioned LTX video with a background `prompt`, or `ltx` for the original adapter. Omitting the field preserves the original API behavior. Auto results include `anchor_frames`, `photographed_frames` and `tracked_frames`. LTX window and seed settings apply to the two LTX methods.

The result includes the full-resolution `output_pattern`, a binary `support_pattern`, the processing rectangle, and the temporal window count. The output EXR preserves Source alpha, auxiliary channels, format and HDR values outside the mask. Nuke uses the binary support to copy the already feathered RGB over the live Source, preserving the original pixels outside the edit even across color-space transforms. The default prompt and custom prompts use a cache keyed by encoder and text after their first use.
