# FBA Edge Extend — NON-COMMERCIAL TEST

**Commercial use of the supplied FBA weights is prohibited.** Marco Forte and François Pitié trained these weights on the Adobe Image Matting Dataset. See the [authors' model terms](https://github.com/MarcoForte/FBA_Matting#models).

In Nuke choose **Kyven → FBA Edge Extend - NON-COMMERCIAL TEST**. Connect the original RGB plate to **RGB** and the soft matte to **Alpha**. The second input reads `rgba.alpha` in the same frame coordinates as the plate. A single-channel matte stored in red needs a Shuffle into alpha.

The node builds a trimap from the matte, estimates foreground colour in a band around the edge, restores original scene-linear RGB in the opaque core, and copies the input alpha to the output. It evaluates each frame independently. **Premult RGBA** is ready for an Over. **Straight RGBA** retains RGB in the extension outside the matte for filtering; premultiply once before compositing. Neural colour recovery in the edge band uses the model's SDR range.

The menu, node tile, properties, and native model identify the non-commercial test. Output metadata contains `exr/kyvenUsage`. Set the EXR Write node's **metadata** to **all metadata** to carry the notice into the file. Pixel values are available for edge inspection.

## Rebuild the local NON-COMMERCIAL TEST model

The generated model is local to the workstation. Use the [upstream MIT source](https://github.com/MarcoForte/FBA_Matting/tree/8dd100d760186150710510ee8d78ed916cdb17a4) and the official FBA checkpoint linked under [Models](https://github.com/MarcoForte/FBA_Matting#models). The exporter verifies the checkpoint's SHA-256 before loading it. From the Kyven root, pass the paths to the upstream checkout and checkpoint:

```powershell
& .\.venv\Scripts\python.exe development/fba/export_model.py <FBA_checkout> <FBA.pth> .runtime/fba/FBA-NON-COMMERCIAL-TEST.pt
& 'C:/Program Files/Nuke16.0v4/Nuke16.0.exe' --nukex -i --safe -t development/fba/create_cat.py
```

The second command creates `models/fba-non-commercial-test/FBA-NON-COMMERCIAL-TEST.cat`. The Nuke group uses the native Inference operator with 1024-pixel tiles and 128-pixel overlap. Its CPU and GPU execution use the same local weights. Restart Nuke to load the Kyven menu entry.
