# MOSS AnyPaint in Nuke

[Generative Fill guide](GENERATIVE_FILL.md) · [Control reference](NODE_CONTROLS.md#generative-fill--moss-anypaint)

## First frame

1. Choose **Kyven → Generative Fill** and **MOSS AnyPaint INT8**. Click
   **Install / Repair Model**. The Windows installer also accepts
   `install.cmd -Model moss-anypaint-int8` or menu choice **13**.
2. Connect the plate to **Source** (input 1) and a Roto matte to **Mask**
   (input 0). Only the alpha from Mask selects the area. Leave room for shadows
   and reflections inside the selection.
3. Choose an operation. Start with **512 px**, **8 diffusion steps** and
   **Auto** crop. Set the cache folder and click **Process Current Frame**.
4. Inspect the result. Use **Grow / Erode** and **Mask Blur** for live edge
   adjustments. Change the matte or prompt and generate again to change content.

| Operation | Suggested prompt |
| --- | --- |
| Auto | `Replace the cardboard box with a woven basket` |
| Remove | Leave blank for background continuation or describe the exposed surface |
| Replace | `A woven basket on a wooden floor in warm afternoon light` |
| Add | `A small blue ceramic vase on the table` |
| Modify | `A dark green wool jacket with brass buttons` |

AnyPaint generates the selected area from the context and a description of the
finished shot. English captions go directly to the text encoder. The worker
converts Russian prompts and editing instructions to English captions locally.
For modifications, include the appearance you want to keep. The masked subject
is hidden from the reference, so identity and shape can change.

For small objects, select **Add** and keep **Auto Crop Small Additions** on.
The worker can enlarge the area around the matte to 512 px before generation.
**Show Model Context** displays that crop. Switch the option off if the object
needs more surrounding context, or use a manual ROI. The original Roto matte
still controls the composite at the plate resolution.

## Mask and cache

The worker receives the original matte after optional inversion. Nonzero alpha
marks editable pixels. The reference is reduced to at most 384 px. Add and
Modify hide the subject with the median surrounding color. Replace also
conceals the outline in the reference and fills the selected pixels from the
surroundings before VAE encoding.

Remove uses an already installed, verified Big-LaMa Native on CPU to estimate
the background. If unavailable, it uses OpenCV inpainting. The estimate guides
the early steps so a tight silhouette is less likely to produce a new object.
MOSS samples the whole selection and makes the final prediction. No extra
model is downloaded. Changing Big-LaMa availability changes the cache key.
If the result contains unwanted objects, describe the exposed surface and
include cast shadows in the selection.

None of these operations expand the sampling mask or the final matte.
The transformer caches reference keys and values at time zero. Each step
restores known source latents at the next noise level.
Maximum pooling keeps thin strokes when reducing to the latent grid.

The model selection is binary. Nuke uses the original fractional alpha for the
final composite and preserves Source alpha, extra channels and RGB outside the
result mask. Full Frame is available on Mage and FLUX. Empty mattes skip generation.
Frames are generated independently. Existing renders stay on disk when switching
models. A different operation or provider changes the generation cache key.
On Windows, Kyven temporarily releases the Nuke Reads for the target frame
when restoring a cached version or writing a result. The previous patch stays
visible during sampling. Reads reconnect when the job finishes or is cancelled.

## Local installation and memory

The [verified bundle](../src/kyven/resources/generative_fill/anypaint_models.json)
is 14.36 GB plus the private Python environment. The model uses MOSS Image Base
INT8 ConvRot, Qwen3.5-9B W4A8 GPTQ, the Base VAE, a rank-32 AnyPaint adapter
and the unmerged FP32 `lora_dmd2.safetensors`. Default sampling uses CFG 1
and shift 5. The [upstream example](https://huggingface.co/yijunwang2/moss-anypaint)
uses qfloat8. Quantization and thin-stroke preservation can change results.

The isolated worker keeps text weights in system RAM. It looks up only the
requested token rows and can run one projection at a time on CUDA. It releases
the encoder before image generation. It reserves VRAM for activations and the reference cache,
then streams layers that do not fit. The maximum working side is 1024 px.
Low Memory caps it at 512 px and runs the VAE on CPU. When possible, an
out-of-memory error retries once at a smaller size. CPU-only runs are supported
and can be slow. Plan for 32 GB RAM and an 8 GB GPU. The core LaMa path remains
available for smaller machines.

The [component notices](../THIRD_PARTY_NOTICES.md#moss-anypaint) cover
Apache-2.0 weights and the separate GPL-3.0 worker. The older MOSS SFT
experiment used a different Edit adapter with unconfirmed commercial permission.
Its weights are not part of AnyPaint.

## Historical results for the retired SFT model, 2026-11-25

RTX 4070 Laptop, 8188 MiB total VRAM; the local 2048x1080 street frame, seed 42,
auto crop/context 256, overlap 32 and exact final alpha. These are cold end-to-end
measurements including model verification and CPU text preparation; the newer
text/reference caches were added afterwards.

| Backend/profile | Working canvas | Steps/thinking | Time | Peak Torch VRAM | Visual result |
| --- | --- | --- | --- | --- | --- |
| Klein Q4 | 720x768 | 4/2 | 118.19 s | 3.31 GiB | Foreground person removed; some invented background geometry |
| MOSS, initial full reference | 720x768 | 20/2 | 1165.31 s | 5.64 GiB | Failed removal: retained the person |
| MOSS, hidden selected reference | 480x512 | 12/1 | 485.27 s | 5.19 GiB | Person removed in raw generation; geometric boundary mismatch remains |

Both MOSS runs completed without an OOM retry. Output outside the supplied mask
was exactly unchanged. These results cover the old SFT model only. The revised raw image removes the person,
but the regenerated entrance and pavement do not align perfectly with the
unchanged surroundings; boundary blending cannot guarantee a correction for that
structural drift.

A subsequent full-checkpoint CUDA microbenchmark at 480x512, with identical
inputs and 34 resident/8 streamed layers, measured one uncached forward at
3.298 s and a cached forward at 1.205 s (2.74x); maximum output difference was
zero. The guarded reference cache was enabled and peak Torch VRAM was 5.31 GiB.
This is a forward-pass comparison, not a claim of 2.74x end-to-end speedup:
first-use text encoding, model loading, cache prefill and decoding still cost
time. Repeated prompts can additionally skip CPU encoding through the bounded
condition cache. The MOSS operation-classification instruction is shorter than
Klein's; its semantic decision still comes from Qwen rather than keyword routing.

### Legacy SFT licensing and provenance

The [OpenMOSS SFT base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) is
Apache-2.0. The [Edit adapter](https://huggingface.co/chinoll/Moss-Image-Edit) has
no explicit weights license in its model card; its author's editing code is GPLv3.
Commercial permission for the older Edit adapter is **unconfirmed**. It is
retired from the normal catalog and excluded from the AnyPaint download.

Quantized checkpoints are pinned from
[Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image).
Only its standalone Apache-2.0 tensor-kernel library is used to read/run those
formats; the ComfyUI application and its graph runtime are not dependencies.
The worker and mask sampler integration are distributed separately under GPL-3.0.
