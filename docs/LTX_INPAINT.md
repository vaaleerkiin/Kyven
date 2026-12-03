# LTX Inpaint

Choose **Kyven → LTX → Inpaint**. Connect the plate to **Source** and a soft roto to **Mask**, or use the alpha embedded in Source. White selects the edit and gray blends the generated RGB with the original in linear light. Include the object's shadow and reflections in the mask if they should disappear.

Enter what should appear in the painted area under **Prompt**, such as “Empty honey-colored wooden floor, with the floorboards continuing across the frame.” An empty prompt uses the surrounding plate and the text embedding prepared during installation. Use **Process Current Frame** for a quick check and **Output → Source** to compare.

**Crop to Input Alpha** is enabled by default. It takes the union of the masks over the requested frame range and adds 128 pixels of context. **Guide Expansion** hides an additional 16 source pixels around the matte from the model. The final EXR uses the original soft matte. Small crops keep their native resolution, with removable border padding to multiples of 32. The default temporal window is 57 frames with 50% overlap.

**Edge Color Match** defaults to **1**. It samples clean plate colors just outside the original matte and adjusts the lighting and color along the generated edge in scene-linear RGB. The correction fades inward and preserves generated texture. Set it to **0** for the raw model colors, or use an intermediate value for a partial match. The model crop needs visible background around the alpha for a match. The API accepts the same setting as `edge_color_match` from 0 to 1.

## Server and models

The authenticated endpoint is `POST /v1/jobs/ltx-inpaint`. The CLI accepts the same payload through `kyven ltx-inpaint --request shot.json`. Source is a full-frame linear Rec.709 RGB EXR sequence. A separate mask can be EXR or PNG. Omitting `mask_pattern` selects Source alpha.

```json
{
  "source_pattern": "D:/shot/source.%04d.exr",
  "mask_pattern": "D:/shot/mask.%04d.exr",
  "output_dir": "D:/shot/inpaint",
  "first_frame": 1001,
  "last_frame": 1001,
  "prompt": "The original empty wooden floor in daylight."
}
```

The result includes full-size EXRs in `output_pattern` and binary edit coverage in `support_pattern`. RGB outside the matte, source alpha and auxiliary channels keep their original samples. The model supplies SDR RGB, and edge matching can carry the surrounding plate's HDR values into the generated boundary. An empty matte passes the original file through. Completed requests reuse the result cache.

Model Manager shares the LTX 2.5 transformer, encoder, VAE and private CUDA runtime with the other LTX nodes. It verifies local weights in the selected folder and installs missing files on request. The 2.5 example uses the **In/Outpainting 0.9** adapter published for 2.3. Kyven uses a single distilled sampling pass. [Model Manager setup](LTX_CLEAN_PLATE.md#model-manager) · [Lightricks adapter](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-In-Outpainting) · [Lightricks 2.5 workflow](https://github.com/Lightricks/ComfyUI-LTXVideo/blob/ced6bad92b82f90028e1e1fd5a37527302550fc5/example_workflows/2.5/LTX-2.5_ICLoRA_Inpaint_Two_Stage_Distilled.json)
