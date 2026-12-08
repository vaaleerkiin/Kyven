# LTX Clean Plate

**Kyven → LTX → Clean Plate** generates a full-frame background from a clip. Connect the original RGB to **Source**. Leave **Prompt** blank for the default empty scene or describe the background and motion you want to see. Use **Process Current Frame** for a still or **Process Frame Range** for a clip. Both use the same adapter. The model decides which foreground elements to remove.

**Working Long Edge → Native** keeps the original pixel grid in the processing area. The worker pads the right and bottom edges to its 32-pixel grid and trims that padding before writing the EXRs. In Full Frame, a 2048 × 1080 source uses a 2048 × 1088 model canvas and returns 2048 × 1080. Choose a smaller working size or temporal window if a shot exceeds available GPU memory.

**Processing Area** defaults to **Full Frame**. For a smaller job, draw a **Manual ROI** in the Viewer or choose **Auto Crop by Alpha**. Auto crop uses the union of positive alpha across the selected range. Connect **CropGuide** or use Source alpha. Empty alpha falls back to the full frame. **Context Padding** expands the rectangle. Both crop modes write RGB only in the processed rectangle and keep its position in the original EXR display window. The guide defines the work area.

**Match Source Color** is enabled by default. Kyven estimates a whole-frame RGB grade from similarly colored areas of the source and prediction and smooths that grade across the selected range. **Output Mode → Source** compares the result with the input. **Create Result Read** opens the cached linear RGB EXRs as an ordinary Nuke Read. The output follows the source outside the rendered frame range.

Before writing each EXR, Clean Plate uses OpenCV to align the generated background to shared features in the corresponding Source frame. The correction works independently of **Match Source Color** and requires matching texture across the processing area. Reprocess the range to apply it to a saved result.

On a frame range, Clean Plate also aligns neighboring generated frames using the measured Source motion and blends nearby samples where their structure agrees. This reduces short-period flicker in the reconstructed texture. Single-frame renders use spatial alignment only.

Older groups preserve their cached outputs. After the first new render the group switches to the full-frame EXRs. Earlier footage comparisons on this site show archived versions of the masked workflow. [Archived comparisons](EXAMPLES.md#parking-lot-chase)

Frame and range jobs write `clean.1001.exr`, `clean.1002.exr` and subsequent frames directly inside **Cache Folder / Cache Name / Version**. The Read follows this sequence as frames are added. Input snapshots, scene-prompt conditioning and temporary render files use the version's `_kyven_work` folder, including on an SMB share.

## Model Manager

**Model Manager…** opens **LTX Clean Plate**. The frame and range buttons both require this adapter.

To install LTX Clean Plate on a Windows x64 workstation with a compatible NVIDIA driver, open **Model Manager…**, paste a Hugging Face read token, and click **Install**. Leave **Existing weights folder** empty for a new installation. Kyven checks access to the required repositories and installs its own Python, CUDA PyTorch and LTX compute libraries. It downloads the missing weights to the Kyven models directory under `ltx/`. The button also accepts a token supplied to the server through `HF_TOKEN`.

If you already have weights, select their folder. Kyven reads matching files in place. A complete library needs no token. The LTX tools reuse the same encoder, video VAE, worker and any matching transformer. Each tool has its own adapter. **Remove Selected** unlinks that tool and keeps the weights on disk.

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

Submit an authenticated `POST /v1/jobs/ltx-clean-plate` request, or run `kyven ltx-clean-plate --request shot.json`. Source is a single-part, full-frame linear Rec.709 EXR sequence with HALF or FLOAT RGB. Nuke handles project working-space conversion.

```json
{
  "source_pattern": "D:/shot/plate.%04d.exr",
  "output_dir": "D:/shot/clean-plate",
  "first_frame": 1001,
  "last_frame": 1049,
  "fps": 24.0,
  "long_edge": "native",
  "color_match": true,
  "window": 49,
  "overlap_percent": 50,
  "prompt": "The original empty street in daylight."
}
```

For alpha-guided crop, set `crop_mode` to `"alpha"` and optionally provide `mask_pattern`. For manual crop, set `crop_mode` to `"manual"` and provide `roi` as `[left, top, right, bottom]` in source-relative pixels with exclusive right and bottom. Both modes accept `context_padding` in source pixels.

The result includes `output_pattern`, `source_size`, `processing_roi`, `content_size`, `canvas`, and the number of temporal windows. The published sequence is lossless FLOAT RGB EXR. Legacy masked requests using `crop_mode: "auto"` retain the current full-frame default.
