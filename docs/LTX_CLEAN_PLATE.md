# LTX Clean Plate

**Kyven → LTX → Clean Plate** reconstructs the background behind people or vehicles in a shot. Connect the plate to **Source** and a soft roto or generated matte to **Mask**. A disconnected Mask uses the alpha of Source. White selects the edit, black keeps Source, and fractional values feather the result.

Describe the empty background in **Empty Scene**. For example, “An empty platform with the tiled wall, timetable and station lights in their original positions.” Click **Process Frame Range**. **Output → Source** compares against the original. **Refresh Frames** picks up upstream pixel edits.

**Crop to Input Alpha** limits the model’s reference video to one rectangle covering the moving mask over the selected range. **Context Padding** adds 128 source pixels on each side by default. The mask still limits the edit on every individual frame with the crop switched off. The model generates RGB from its video reference and scene description. Kyven enforces the edit boundary when it composites the prediction in linear light.

Small regions retain their native pixel grid. The worker pads to the LTX grid and strips the padding before compositing. The default temporal window is 49 frames with 50% overlap. **Working Long Edge** defaults to a maximum of 1920. A completely empty mask passes the shot through without starting an inference worker.

## Model Manager

On a Windows x64 workstation with a compatible NVIDIA driver, open **Model Manager…**, paste a Hugging Face read token, and click **Install**. Leave **Existing weights folder** empty for a new installation. Kyven checks access to the required repositories and installs its own Python, CUDA PyTorch and LTX compute libraries. It downloads the missing weights to the Kyven models directory under `ltx/`. The button also accepts a token supplied to the server through `HF_TOKEN`.

If you already have weights, select their folder. Kyven reads matching files in place and shows the actual path and Hugging Face link for each file. A complete library needs no token. Alpha Gen and Clean Plate share the transformer, encoder, VAE and worker. Each node has its own adapter. **Remove Selected** unlinks that node and keeps the weights on disk.

The token is used for one installation. For a gated repository, request access on its model page with the same account. [Base weights](https://huggingface.co/Lightricks/LTX-2.5) · [Clean Plate adapter](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Clean-Plate) · [Hugging Face gated access](https://huggingface.co/docs/hub/models-gated)

For command-line setup with `HF_TOKEN` supplied to the server environment, run the commands below from Kyven.

```powershell
.\.venv\Scripts\kyven.exe ltx-clean-plate --install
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
  "prompt": "The empty station platform with its original lighting.",
  "crop_mode": "auto",
  "context_padding": 128
}
```

The result includes the full-resolution `output_pattern`, a binary `support_pattern`, the processing rectangle, and the temporal window count. The output EXR preserves Source alpha, auxiliary channels, format and HDR values outside the mask. Nuke uses the binary support to copy the already feathered RGB over the live Source, preserving the original pixels outside the edit even across color-space transforms. The default prompt and custom prompts use a cache keyed by encoder and text after their first use.
