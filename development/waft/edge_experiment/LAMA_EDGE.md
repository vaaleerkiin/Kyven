# Clean plate edge experiment

`lama_edge.py` is a local experiment. It does not register a node, start
Kyven Server or save intermediate frames. It uses the weights already in
the Kyven model catalog for [Big-LaMa](https://github.com/advimman/lama)
and [Background Matting V2](https://github.com/PeterL1n/BackgroundMattingV2).
The weights are separate from the code.

Run in the Kyven Python environment from the repository root. Feed one shot
at a time as a sequence of aligned (RGB, alpha) NumPy arrays. Use straight
sRGB values in [0, 1] for the network input, and linear coverage in [0, 1].

```python
from pathlib import Path
from development.waft.edge_experiment.lama_edge import generate, render

estimates = generate(frames, Path("models"), dilate=4)
for rgb_linear, alpha in render(estimates, extend_size=16, alpha_mix=0):
    # Inspect unpremultiplied output or composite using this foreground.
    premult = rgb_linear * alpha[..., None]
```

The sequence uses one frame of lookahead. LaMa sees a mask expanded beyond
coverage 0.018. The foreground estimate is checked against the subject's
interior and the local background. OpenCV flow aligns the previous and next
frames and rejects inconsistent matches. Colour repair includes the first
few near-opaque pixels where the background may still be visible. The final
16 pixels extend RGB under zero alpha. At the default settings the input
alpha passes through exactly. The optional alpha_mix can reduce coverage
and was left at zero for review.

## City review

The test used frames 1032–1050 with the sRGB source snapshots and the
original float LTX alpha. Both networks ran on the lower-left 768 × 960
pixels. The solver used `roi=(slice(64,None),slice(None,576))` within that
area. On frames 1035 and 1044 the 4 px mask expansion had less RGB error
than 10 or 20 px on the same held-out outer three pixels with alpha below
0.002. This measures visible backing and cannot establish the true colours
under the person.

The review EXRs contain straight linear sRGB, the source on the source
layer and the estimated background on the lama layer within the test ROI.
The images come from SDR input. Evaluate scene-linear HDR sources and
longer sequences separately before production use.
