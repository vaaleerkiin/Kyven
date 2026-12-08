# MiniMax H3 Inpaint

[Choose a tool](NODES.md) · [Nuke workflow](NUKE.md) · [Server API](SERVER.md)

MiniMax H3 edits the masked area across a video shot. For independent still-frame edits, use [Generative Fill](GENERATIVE_FILL.md). For a full-frame background, use [LTX Clean Plate](LTX_CLEAN_PLATE.md).

## First shot

1. [Prepare the local runtime and weights](#local-setup).
2. In Nuke choose **Kyven → MiniMax H3 Inpaint**. Connect the shot to **Source** and an animated matte to **Mask**. With Mask disconnected the node uses Source alpha. White permits an edit, black preserves Source and gray mixes the result in scene-linear RGB.
3. Set **Cache Folder**, **Cache Name** and **Version**. Pick a representative frame for **Process Current Frame**. Choose **Input** or an inclusive **Custom** range for **Process Frame Range**. **Global** uses the project range.

## Mask and prompt

- **Remove** matches the surrounding background. Leave **Prompt** blank or describe the background you want to reveal.
- **Replace** describes what should appear in place of the masked object, including material, color and motion.
- **Add** uses a matte over the new object's intended footprint. Include its shadow or reflection if the result should generate one.
- **Edit a background** can use a foreground matte with **Invert Mask** enabled. This protects the subject and edits the background.

Use **Latent Mask** for targeted edits such as clothing. It starts from the source video latent and samples only the marked region. **Fun ControlNet** uses a masked guide and can suit broad background replacement. Older saved nodes retain Fun ControlNet when opened. [ComfyUI native latent masks](https://github.com/Comfy-Org/ComfyUI/pull/15375)

Range processing uses overlapping video windows. Use **Output → Source** to compare without rerendering. The result outside the mask comes from the original Source, including its alpha and other channels. For clean edges, use a soft matte and adjust **Guide Expansion**. This expands what the model can see as editable, while the actual composite still uses the original matte.

Start at **384 px / 22 frames** on an 8 GB GPU. For a memory error use a smaller **Working Long Edge** or **Temporal Window**. Larger crops provide more detail. Process different shots separately. MiniMax H3 may change the look or motion inside the edited area, so review occlusions and window transitions.

## Local setup

The node uses the compact MiniMax H3 weights in a private ComfyUI backend with CUDA. The runtime binds to loopback and uses only local model nodes. The current compact profile uses the Kijai W4A8 FL2VA transformer, the Qwen3-VL 4B encoder, ClipProj, MiniMax's video VAE and the Fun ControlNet model patch. [MiniMax H3](https://github.com/MiniMax-AI/MiniMax-H3) · [Fun ControlNet](https://docs.comfy.org/tutorials/video/minimax/minimax-h3-fun-controlnet) · [ClipProj](https://github.com/nicolab28/ComfyUI-ClipProj)

1. Install **Kyven Base Runtime** through Model Manager. Prepare a separate CUDA-enabled Python environment for ComfyUI.
2. Place the ComfyUI checkout at `.runtime/minimax-h3/ComfyUI`. It must contain `comfy_extras/nodes_minimax_h3.py`. Install that checkout's Python dependencies in the ComfyUI environment.
3. Place ClipProj in `ComfyUI/custom_nodes/ComfyUI-ClipProj`. Download the five files listed below into the matching folders inside `ComfyUI`.
4. Kyven uses `.runtime/minimax-h3/.venv/Scripts/python.exe` by default on Windows. Set `KYVEN_MINIMAX_PYTHON` or put the absolute `python` path in `runtime.json` to use another interpreter. Set `KYVEN_MINIMAX_HOME` to use a different runtime folder.

| Folder inside ComfyUI | Weight |
| --- | --- |
| `models/diffusion_models/` | [`minimax_h3_fl2va_pruned_w4a8_mixed.safetensors`](https://huggingface.co/Kijai/MiniMax-H3-experimental/blob/43680538b2fc75274b1852b41b1e9cc7956b5dfb/minimax_h3_fl2va_pruned_w4a8_mixed.safetensors) |
| `models/text_encoders/` | [`qwen3vl_4b_int8_convrot.safetensors`](https://huggingface.co/Winnougan/Comfy-Qwen3-VL-INT8/blob/f61467f369419eabdf51e4ccf051194db556db24/qwen3vl_4b_int8_convrot.safetensors) |
| `models/clip_projections/` | [`mmh3-4b-ClipProj-v3.1.safetensors`](https://huggingface.co/NicoLab28/ClipProj-MiniMax-H3/blob/2ebdbcdc27a29a9607efdb221a9afcb9a0cdd808/mmh3-4b-ClipProj-v3.1.safetensors) |
| `models/vae/` | [`minimax_h3_video_vae_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/4b53a35191437de05370da548e59aeabe2a5a09a/vae/minimax_h3_video_vae_int8_convrot.safetensors) |
| `models/model_patches/` | [`minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/4b53a35191437de05370da548e59aeabe2a5a09a/model_patches/minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors) |

On Windows with 8 GB of VRAM, set `"cpu_vae": true` and `"conservative_offload": true` in `runtime.json` if the Comfy worker exits while encoding or sampling. This runs video encoding and decoding on the CPU and keeps diffusion sampling on CUDA with sequential weight transfers.

Kyven Server accepts the same job at `POST /v1/jobs/minimax-inpaint` with its existing bearer token. It reads a full-frame linear Rec.709 EXR sequence and optional EXR or PNG masks, and publishes full-resolution EXRs in the selected Cache Folder.

See the [control reference](NODE_CONTROLS.md#minimax-h3-inpaint) for options and factory values. For a runtime error, check [Troubleshooting](TROUBLESHOOTING.md#minimax-h3-video-edits).

## Tests

Run `pytest tests/test_minimax_h3.py` for request, cache, cancellation and composition checks. Set `KYVEN_TEST_MINIMAX_RUNTIME=1` to validate actual ComfyUI frame exchange and `KYVEN_TEST_MINIMAX_GPU=1` to render a short shot with the real local weights. Set `KYVEN_NUKE_EXECUTABLE` and run `pytest tests/test_nuke_runtime.py -k minimax` for the Nuke control, export, readback and save/reopen test.
