"""Build either of the native, local H3 inpainting graphs."""
WEIGHTS = {
    "diffusion_models": "minimax_h3_fl2va_pruned_w4a8_mixed.safetensors",
    "text_encoders": "qwen3vl_4b_int8_convrot.safetensors",
    "clip_projections": "mmh3-4b-ClipProj-v3.1.safetensors",
    "vae": "minimax_h3_video_vae_int8_convrot.safetensors",
    "model_patches": "minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors",
}


def workflow(request, canvas, count, input_file, output_file):
    def node(class_type, **inputs):
        return {"class_type": class_type, "inputs": inputs}

    width, height = canvas
    latent_mask = request.edit_method == "latent_mask"
    graph = {
        "1": node("KyvenH3LoadFrames", filename=input_file),
        "2": node("UNETLoader", unet_name=WEIGHTS["diffusion_models"], weight_dtype="default"),
        "3": node("VAELoader", vae_name=WEIGHTS["vae"]),
        "6": node("CLIPLoader", clip_name=WEIGHTS["text_encoders"], type="krea2", device="default"),
        "7": node("ClipProjApply", clip=["6", 0], projection=WEIGHTS["clip_projections"]),
        "8": node("MiniMaxH3ImageToVideo", clip=["7", 0], vae=["3", 0], width=width, height=height,
                  length=count, prompt=request.prompt),
        "9": node("BasicGuider", model=["2" if latent_mask else "5", 0], conditioning=["8", 0]),
        "10": node("BasicScheduler", model=["2", 0], scheduler="simple", steps=request.steps, denoise=1.0),
        "11": node("KSamplerSelect", sampler_name="res_multistep"),
        "12": node("RandomNoise", noise_seed=request.seed),
        "13": node("SamplerCustomAdvanced", noise=["12", 0], guider=["9", 0], sampler=["11", 0],
                   sigmas=["10", 0], latent_image=["17", 0] if latent_mask else ["8", 1]),
        "14": node("VAEDecode", samples=["13", 0], vae=["3", 0]),
        "15": node("KyvenH3SaveFrames", images=["14", 0], filename=output_file),
    }
    if latent_mask:
        graph["16"] = node("VAEEncode", pixels=["1", 0], vae=["3", 0])
        graph["17"] = node("KyvenH3SeedPlate", target=["8", 1], source=["16", 0], mask=["1", 1])
    else:
        graph["4"] = node("ModelPatchLoader", name=WEIGHTS["model_patches"])
        graph["5"] = node("MiniMaxH3FunControlNetApply", model=["2", 0], model_patch=["4", 0], vae=["3", 0],
                          strength=1.0, start_percent=0.0, end_percent=1.0, source_video=["1", 0], mask=["1", 1])
    return graph
