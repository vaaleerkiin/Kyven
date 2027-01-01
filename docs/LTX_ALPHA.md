# LTX Alpha Gen

**Kyven → LTX → Alpha Gen** creates a soft foreground matte from an RGB plate. The model picks the subject from the footage. For a shot that needs a specific person selected by points, use [Segment](SEGMENT.md).

Use the matte as a first roto pass. Play it over a checkerboard and inspect fast hands, blurred edges and gaps between limbs.

## A runner in motion

[![Source, predicted alpha and the runner composited over a checkerboard](images/demos/ltx-pf0061/alpha.jpg)](images/demos/ltx-pf0061/alpha.mp4)

The camera pans with a runner through a parking lot. A loose animated box locates the crop. Alpha Gen predicts the silhouette from the RGB sequence. Watch the gap between the legs as the feet cross, then step through the fast hand gesture around frame 45. The matte keeps the separation between the legs more consistently than the outline of the swinging hand.

[Play all 49 frames](images/demos/ltx-pf0061/alpha.mp4) · [See the capture settings](EXAMPLES.md#parking-lot-chase)

## In Nuke

1. Open **Model Manager…** on the node and [install the Alpha Gen adapter](#local-worker-setup).
2. Connect the original plate to **Source**. Choose **Global**, **Input** or **Custom** for the inclusive frame range.
3. Set **Cache Folder**, **Cache Name** and **Version**. Click **Process Frame Range**. **Process Current Frame** is a quick single-image check.
4. Use **Alpha** to inspect the matte in RGB, **Source + Alpha** for the original plate carrying the matte, and **Cutout** to inspect the premultiplied result. **Create Result Read** exposes the half-float EXR sequence as a regular Nuke Read with one raw `A` channel at the source dimensions and frame numbers.
5. After changing upstream pixels, use **Refresh Frames** before processing again. **Cache Frames** prepares the selected range on its own. The active render shows progress and supports cancellation. Completed mattes are readable after stopping the server or reopening the script.

With **Cache Folder** set to `D:\shot`, **Cache Name** set to `roto`, and **Version** set to `v001`, frame 1001 is `D:\shot\roto\v001\alpha.1001.exr`. Processing another frame or a range updates the same sequence. Windows UNC paths and mapped drives visible to Kyven Server use the same layout. Input snapshots, the file-backed guide and job scratch use `_kyven_work` inside the version. Allow space for them on the selected volume.

The Nuke adapter uses the shared project-color transform when exporting model RGB as sRGB. Only this model input undergoes the transform. **Source + Alpha** takes RGB and auxiliary channels from the connected plate, including HDR values.

On the 57-frame 1920 × 1080 test clip, caching the RGB plate and crop mask took 5.4 seconds, down from 44.1 seconds. A second **Cache Frames** pass reused all 57 pairs in under 0.1 seconds. These timings cover input caching only.

## Recover a long render

After sampling, Alpha Gen saves the final latents at their original precision in `_kyven_work/ltx_alpha/decode/` inside the selected cache version. Once the full matte has been verified and published, Kyven removes this temporary file.

If decoding stops, keep the same **Cache Folder**, **Cache Name**, **Version**, source frames, range, settings and model installation. Resolve the cause of the interruption and retry that range. The worker checks the saved samples and skips guide encoding and sampling. Decoding starts at the beginning of the range to preserve temporal context. The worker reports **Restored saved samples** when it finds a valid checkpoint.

Changing the inputs or render settings can require a new sampling pass. A damaged checkpoint stops recovery with a message identifying the file. Restore a good copy or move the damaged file aside to start fresh. Interruptions before the checkpoint was saved still require sampling.

In Alpha Web, **Overnight** retries the same range once on a decode memory error with saved samples. If the retry also runs out of memory, the usual shorter overlapping sections take over. Checkpoint recovery requires a render started with this version of the worker.

## Update Alpha Web and restart Kyven Server

1. Finish active jobs or use **Cancel All** in Alpha Web and wait for cancellation to finish. Cancelling an older worker discards its unfinished sampling pass. Close the launcher with **Ctrl+C** only after all jobs have stopped. Keep Model Manager and other clients idle during the update.
2. From the Kyven folder, run `git pull --ff-only` and then `.\alpha-web.cmd --restart-server`. The launcher backs up the stopped Overnight journal beside the original, checks the local server queue and restarts the idle backend. An ordinary launch can reuse the previous server process.
3. Check the restored shot list and settings in the new tab. Turn **Overnight** back on and check the timeout before clicking **Run Queue**. Cancelled jobs require explicit resubmission. Completed shots keep their files. Choose a new version if any pending shot already has published EXRs.

## Processing area

**Full Frame** processes the whole source. For a fixed processing rectangle, select **Manual ROI** and draw it in the Viewer. **Context Padding (px)** expands that rectangle. **Show Area** displays the final bounds used for the shot.

Set **Crop Mode** to **Auto Crop by Alpha** to spend inference time on the area around a rough matte. Connect the guide to **Mask**, or leave that socket empty to use the alpha on **Source**. The guide can be a loose roto shape. Alpha Gen uses the guide to locate the crop and predicts the silhouette from the RGB pixels within it.

**Context Padding (px)** adds 128 source pixels on each side by default. Kyven takes the union of positive alpha across the requested frames, adds the padding and clips the box to the plate. The same box applies throughout the range, including frames where the guide is empty. The output EXR has the original size, with the predicted alpha at its source coordinates and zero outside the box. An entirely empty guide falls back to the full frame. An opaque full-frame guide also uses the full frame. A subject crossing most of the picture will give a larger crop.

The line beside **Show Area** gives the current frame number and source resolution. Turn on **Show Area** with the node panel open and Viewer overlays enabled (Q). The rectangle covers the selected range. You can read its size with context and the model image size before grid padding. If the current frame has a smaller crop, the panel shows that size too. Set **Range** to **Custom** with the same **First** and **Last** to see a single frame's rectangle.

## Repair part of a matte with Keymix

If a hand flickers in an otherwise good matte, draw a **Manual ROI** around the hand and process the range in Alpha Gen. Leave room inside the rectangle for the transition.

1. In **Output**, click **Create Keymix Mask**. The new **KyvenKeymixMask** node fills the drawn rectangle with white and stays black outside it. **Context Padding** gives the model extra pixels without expanding this mask.
2. In a Nuke **Keymix**, connect the existing matte to **B**, Alpha Gen to **A**, and **KyvenKeymixMask** to **mask**. Set **channels** to **alpha** and the mask channel to **rgba.alpha**. This keeps RGB from B and replaces only the selected part of its alpha.
3. On the mask node, increase **Erode (px)** to pull all four edges inward. Increase **Softness (px)** to fade inward from those edges. Both start at zero. You can adjust them during playback without processing again.

Each mask follows **Manual ROI** on its Alpha Gen node. Moving the rectangle updates the mask immediately. Process the range again if the new area needs a new prediction. The mask uses the Source format at creation, so create a new mask if you switch to a different source resolution.

## Temporal Fusion settings

The initial settings follow the 57-frame Alpha Gen Beta reference. The worker uses one full spatial tile, a shared noise field, Euler with eight fixed sigma steps, CFG 1, seed 42 and adapter strength 1. It encodes a fresh guide for each temporal window. The native LTX Conv VAE decodes the final sequence in one continuous pass. Kyven writes the red channel as coverage as each group of frames becomes available, with white for foreground. The VAE keeps its temporal state across these writes.

**Working Long Edge** defaults to 1920 and acts as a maximum after cropping. The short-edge limit is 1088 pixels. Any region that fits both limits keeps its native pixel grid. The worker pads the right and bottom edges to multiples of 32, with a model minimum of 64 pixels per axis. For example, a 1280 × 720 plate uses a 1280 × 736 canvas. The worker strips those 16 extra rows on output. Regions over a limit are downsampled proportionally and their predicted matte is restored using bicubic filtering. The node status shows the image size used for inference and the padded canvas.

**Frame Hold** follows the workflow used by Flame compositor ken5319. Leave it at **×1** for normal motion or try **×2**, **×3**, **×4** or **×8** for moving edges. At ×3 the model sees A once, B three times, C three times, and so on. The exact RGB copies preserve the motion blur in the plate. Kyven keeps the last alpha of each hold (positions 0, 3, 6, … at ×3) and writes one EXR per original frame at the original timing. With a 145-frame window, ×3 covers 49 source frames and ×4 covers 37. Use **Process Frame Range** to compare motion. All settings give the same input for a single frame.

**Temporal Window** counts frames after Frame Hold and defaults to 57. At ×8, eight source frames fill one 57-frame window. Longer held sequences take more processing time, temporary disk space and decode memory. On a GPU with more memory, try windows of 97, 105, 145 or 193. **Custom** accepts windows from 9 to 993 in steps of eight and rounds your entry to the nearest supported length. For example, 100 becomes 97. Larger windows can change the matte and need more VRAM.

**Frame workload** at the bottom of the node shows the selected range, its length after Frame Hold, any end padding and the total frames across windows per denoising step. For 49 input frames at ×4, the first frame and 48 groups of four give 193 frames. With a 57-frame window, 50% overlap uses 6 windows (342 frames per step), and 25% uses 4 (228 frames per step). Both settings output 49 alpha frames.

**Temporal Overlap** defaults to **50%**. Choose **25%** to try fewer windows on a long shot. Each window of 57 input frames covers 8 positions on the model's compressed time grid. The planner rounds the requested share down to whole positions, keeps at least one, then spaces the windows evenly so the last one ends with the padded shot. The actual overlap can be larger.

At window sizes of 9 and 17 frames, both settings request one shared position. A range that fits in one window also uses the same render at either setting. The Nuke status shows the window count.

For a 105-frame shot at ×1 with a window of 57, counting from frame 1, the settings produce these inclusive ranges.

| Temporal Overlap | Windows | Shared source frames per adjacent pair |
|---|---|---:|
| 50% | 1–57, 25–81, 49–105 | 33 |
| 25% | 1–57, 49–105 | 9 |

At each of the eight denoising steps, every window predicts its next state from the shared latent sequence. The sampler averages those predictions using Gaussian weights, with more weight near the center of each window. At the first overlapping latent position of each later window, it keeps the earlier predictions. The combined sequence goes into the next step. The VAE decodes the final sequence into alpha frames after all eight steps. Reducing the overlap can change the silhouette near a join, especially during fast motion or occlusion.

The worker repeats the final input to reach at least nine frames and a valid `8n+1` length, then trims the padding. Project FPS supplies the conditioning timebase. A current-frame render has different temporal context from the same frame rendered as part of a shot.

On an RTX 4070 Laptop GPU with 8 GB VRAM, the same 57-frame 1920 × 1080 shot took 6 min 30 s at full frame and 2 min 17 s with the alpha crop. Including 128 pixels of context, the crop covered 623 × 1000 native pixels on a 640 × 1024 canvas. Peak memory reserved by PyTorch was 8086 MiB at full frame and 4128 MiB with the crop. Both runs wrote 57 full-resolution EXRs.

On a separate nine-frame 853 × 479 plate, processing through the Nuke button took 85 s at full frame and 80 s with a 243 × 395 crop. Each uncached job starts a worker and loads the video models, which also takes time on small shots.

## Local worker setup

Open **Model Manager…**, choose a transformer precision, enter a Hugging Face read token for an account with access to the base model and Alpha Gen adapter, then click **Install**. The tested default is **INT8 ConvRot**. If the download fails, **Manual Setup** lists each file and its destination. [LTX Model Manager](LTX_CLEAN_PLATE.md#model-manager)

To use weights already on disk, choose **Existing weights folder** in the dialog or run the following from Kyven with the path to your library.

```powershell
.\.venv\Scripts\python.exe scripts/setup_ltx_alpha.py --models 'D:\Kyven\models\ltx'
.\.venv\Scripts\kyven.exe ltx-alpha --status
```

Setup installs pinned Python, CUDA PyTorch and compute modules under `.runtime/ltx-alpha`. It verifies existing weights by SHA-256 and reads them in place. The node only contacts Kyven Server. The worker imports inference libraries directly and runs offline.

Setup compiles the Python modules used by the render worker into a Kyven-owned bytecode cache and encodes the empty prompt once with the local Gemma encoder. The first shot reads both caches. The embedding is shared across shots, crop settings, and temporal windows. Replacing the encoder or updating its tokenizer or text libraries selects a new embedding on the next setup.

To include Alpha Gen when installing Kyven, run `.\install.ps1 -Model none -LtxModels 'D:\Kyven\models\ltx'` with your own weights folder. Subsequent runs of `install.ps1` refresh an existing Alpha Gen installation automatically. To refresh just these caches, run `.\.venv\Scripts\python.exe scripts/setup_ltx_alpha.py --if-installed`.

| Model role | File inside the selected models folder for the default INT8 setup |
| --- | --- |
| Distilled transformer | `diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors` |
| Video VAE | `vae/ltx-2.5-video-vae-conv-bf16.safetensors` |
| Alpha Gen adapter | `loras/ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors` |
| Empty-prompt encoder | `text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors` (the matching local file with the `-v2` suffix is also accepted) |

With an already prepared environment, `kyven ltx-alpha --link-models PATH --core COMPUTE_ROOT --python PYTHON_EXE` links it directly and prepares the same caches. Relink after replacing weights or updating the compute libraries. The LTX worker uses CUDA with dynamic weight offload and releases worker memory when the job ends. The linked runtime must support native Conv VAE output buffers and `prepare_decode`.

For 700 frames at ×1 on a 1920 × 1088 canvas, streaming avoids the 16.46 GiB float32 RGB output buffer for 705 padded frames. The FP32 latent checkpoint takes about 89 MiB on disk. Allow separate disk space for the file-backed guide, snapshots and EXRs. The decoder still needs GPU memory for intermediate features, which can grow with the shot length and Frame Hold.

## API and cache

Submit an authenticated `POST /v1/jobs/ltx-alpha` request, or run `kyven ltx-alpha --request shot.json` with the same payload.

```json
{
  "source_pattern": "D:/shot/model-rgb/plate.%04d.png",
  "output_dir": "D:/shot/mattes",
  "first_frame": 1001,
  "last_frame": 1097,
  "fps": 24.0,
  "long_edge": 1920,
  "window": 57,
  "frame_hold": 1,
  "overlap_percent": 50,
  "seed": 42
}
```

Supply display-encoded RGB PNG, JPEG or TIFF frames at one size. To crop, pass `"crop_mode": "auto"` and optionally `"context_padding": 128` and an absolute `mask_pattern` such as `D:/shot/mask/guide.%04d.png`. Separate guides must match the source dimensions and frame numbering. The worker reads their alpha channel, or grayscale/red coverage for a guide stored without alpha. Omitting `mask_pattern` uses the embedded source alpha. The default `crop_mode` is `full`.

Poll `GET /v1/jobs/{id}` or cancel via `POST /v1/jobs/{id}/cancel`. Set `overlap_percent` to 25 or 50. Omitting it uses 50. The result includes `output_pattern`, frame count, `temporal_windows`, `source_size`, `content_size` before padding, `canvas`, and `processing_roi` as left, top, right, bottom in top-left source coordinates with exclusive right and bottom. It also reports an empty-guide fallback and cache-hit status.

The cache covers the whole shot. Source contents, active guide contents, crop and inference settings, and local model/runtime identities determine reuse. Nuke sends `artist_sequence: true` to publish verified frames at the version root. API clients that omit this field keep the immutable generation layout.

Model behavior and terms are described in the [Alpha Gen model card](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen).
