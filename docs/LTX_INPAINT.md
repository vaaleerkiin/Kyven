---
search:
  exclude: true
---

# LTX Inpaint compatibility

Previously saved groups remain supported. For a new masked video edit, see [MiniMax H3 Inpaint](MINIMAX_INPAINT.md).

Use this node to preview a replacement or addition. It renders in Nuke. An object's shape, markings or color can change between frames, especially when it reappears after an occlusion. In the example below, the cone's reflective bands change width.

Open the saved Nuke group. Connect the plate to **Source** and a soft roto to **Mask**, or use the alpha embedded in Source. White selects the edit and gray blends the generated RGB with the original in linear light. Include the object's shadow and reflections in the mask if they should disappear.

Enter what should appear in the painted area under **Prompt**, such as “Empty honey-colored wooden floor, with the floorboards continuing across the frame.” An empty prompt uses the surrounding plate and the text embedding prepared during installation. Use **Process Current Frame** for a quick check and **Output → Source** to compare.

An empty prompt lets LTX invent a replacement. In the static cone test it filled the mask with a person. For removal on a moving camera, use **LTX → Clean Plate** and click **Process Frame Range**. For a prompted edit with this Inpaint adapter, describe the material, object or motion you want inside the mask. [Clean Plate guide](LTX_CLEAN_PLATE.md)

**Crop Mode** defaults to **Auto Crop by Alpha**. It takes the union of the masks over the requested frame range and adds 128 pixels of context. **Guide Expansion** hides an additional 16 source pixels around the matte from the model. The final EXR uses the original soft matte. Small crops keep their native resolution, with removable border padding to multiples of 32. The default temporal window is 57 frames with 50% overlap.

Choose **Full Frame** to give the model the whole image, or **Manual ROI** to draw a fixed rectangle in the Viewer. The edit uses the input mask inside the padded rectangle. Outside it the output keeps the source pixels.

The node shows the source resolution for the current frame. Turn on **Show Area** to see the selected range's crop in the Viewer and read its size beside the model image size. Large crops scale down to fit **Working Long Edge** and a 1088 px short edge. For a longer **Temporal Window**, try 105 or 145 frames. **Custom** supports 9 to 993 frames in steps of eight. Longer windows need more GPU memory.

**Edge Color Match** defaults to **1**. It samples clean plate colors just outside the original matte and adjusts the lighting and color along the generated edge in scene-linear RGB. The correction fades inward and preserves generated texture. Set it to **0** for the raw model colors, or use an intermediate value for a partial match. The model crop needs visible background around the alpha for a match. The API accepts the same setting as `edge_color_match` from 0 to 1.

## Three edits on a moving shot

These are independent renders of the same 49 frames. Each comparison shows the source, the animated edit matte and the result at the same instant.

### Remove the runner

[![Before, removal matte and LTX Inpaint (Beta) reconstruction](images/demos/ltx-pf0061/remove.jpg)](images/demos/ltx-pf0061/remove.mp4)

The matte clears the runner and the immediate contact shadow. **Recover Background** was set to **1** for removal. It uses the same native source matching as Clean Plate to restore the playground, curb and parking stripes where the camera reveals them in other frames. Keep the default of **0** when adding an object or changing clothing, so the generated edit stays visible. The server accepts `plate_match` from 0 to 1.

[Play the removal](images/demos/ltx-pf0061/remove.mp4) · [Compare Clean Plate](images/demos/ltx-pf0061/clean-plate.mp4)

### Change the sweatshirt

[![Before, garment matte and LTX Inpaint (Beta) wardrobe change](images/demos/ltx-pf0061/change.jpg)](images/demos/ltx-pf0061/change.mp4)

The prompt asks for a high-visibility yellow sports jacket. LTX Inpaint (Beta) turns the dark printed sweatshirt into a lime-green jacket with a visible front zip. Watch the cuff as the hand crosses the chest and the folds as the runner turns away.

[Play the wardrobe edit](images/demos/ltx-pf0061/change.mp4)

### Add an object to the pavement

[![Before, ground-tracked edit matte and LTX Inpaint (Beta) traffic-cone trial](images/demos/ltx-pf0061/add.jpg)](images/demos/ltx-pf0061/add.mp4)

The red-orange cone stands on the asphalt, disappears behind the runner’s legs and reappears. The widths of its reflective bands change after the occlusion. The edit matte follows the pavement and a foreground holdout protects the runner. A separate trial requested a branching pavement fracture. Its output appeared as a smudge even after stabilizing a native-resolution crop. [Play the fracture trial](images/demos/ltx-pf0061/fracture-test.mp4)

[Play the ground edit](images/demos/ltx-pf0061/add.mp4) · [All five results and capture settings](EXAMPLES.md#parking-lot-chase)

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
