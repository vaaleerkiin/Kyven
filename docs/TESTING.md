# Testing Kyven

[Documentation home](README.md) · [Project scope](../PROJECT_BIBLE.md)

## Host-independent checks

The tracker suite also has a [licensed Nuke run](#tracker-checks-in-terminal-nuke).

Use a development environment with the core package, pytest, ruff and OpenEXR installed:

```powershell
python -m pip install -e ".[dev,dlss]"
python -m pytest -q -p no:cacheprovider
python -m ruff check src hosts tests
git diff --check
```

These checks use synthetic images/providers, temporary cache roots and fake Nuke APIs. They do
not download model weights or claim GPU inference quality. Distribution tests verify packaged
worker/model identities when complete binaries are present; LFS pointers cannot pass the complete
WAFT distribution check.

Regression coverage includes input snapshot reuse/refresh, settings changes, missing/corrupt media,
cancelled exports, corrupt SQLite recovery, preserved media, batched/concurrent operations, and the
distinction between corruption and lock/read-only/I/O errors. Refine checks cover Cattery-style
erosion/dilation averaging and 0.01/0.99 cutoffs, empty/full/soft masks, unequal and large erosion/dilation
radii, preview/model/saved-guidance equality, ROI clipping, preserved outside alpha and cache hits.
Output tests reject NaN/Infinity and invalid shapes before successful publication. Other suites cover
job cancellation, model lifecycle, artifact restoration, deterministic keys, old DLSS mappings,
interface callbacks, alpha-only legacy selectors, Link_Knob reordering and the Git-free installer contract.

## Windows SMB checks

```powershell
python -m pytest tests/test_smb_cache.py tests/test_ltx_alpha.py tests/test_ltx_clean_plate.py tests/test_cache_manifest.py -q -p no:cacheprovider
```

The fault tests simulate dropped connections and missing acknowledgements on a temporary filesystem.
Use a disposable version on a test share for the Windows integration checks.

1. Exercise both a UNC path and a mapped drive with a long shot name. Cache inputs in Nuke,
   process Alpha Gen and Clean Plate, and record the output hashes and manifests.
2. Interrupt the test client's connection during input refresh, output copy and replacement.
   Check retry messages, cancellation and reconnection. Compare all published hashes from a
   second client and confirm the manifest only describes completed frames.
3. Keep the client offline beyond the retry limit. Reconnect and repeat the same job. Verify
   the worker does not generate twice when a complete pending result exists. Change one input
   and check that the old result is rejected.
4. Check a Read holding an old frame open, concurrent publishers, low free space and denied rename
   permissions. Confirm the share supports byte-range locks, flush and same-directory replacement.
   Check the server log for the operation, path, error code, traceback and any rollback backups.

## Real Nuke checks

The LTX checks cover Alpha Gen and Clean Plate. Run `tests/nuke/ltx_alpha.py` in terminal Nuke to check the matte graph and saved EXR readback. The licensed tests in `tests/test_nuke_runtime.py` check the Clean Plate Guide and the Model Manager dialog in offscreen Qt. [Moving-shot render results and settings](EXAMPLES.md#parking-lot-chase)


### Tracker checks in terminal Nuke

Run from the checkout with the Kyven environment installed. Set the executable to your licensed NukeX installation.

```powershell
$env:KYVEN_NUKE_EXECUTABLE = 'C:\Program Files\Nuke16.0v4\Nuke16.0.exe'
.venv\Scripts\python -m pytest tests/test_tracking.py -q -p no:cacheprovider
```

The integration tests launch Nuke with `--nukex -i -t`, generate temporary plates and caches, and exercise the real node callbacks. They cover point reacquisition, two planes with different motion, corrections, native exports, missing cache frames, version rollover and saved-script reload. To include AI Hybrid checks, set `KYVEN_TAPIR_CHECKPOINT` to the installed BootsTAPIR checkpoint and `KYVEN_TEST_TAPNEXT=1` with TAPNext++ installed. [Artist workflows and example frames](TRACKING.md)

### Other Nuke runtime checks

Set the licensed executable explicitly. The test starts a fresh process, creates synthetic 12x10
images and saves a temporary script; it does not operate on the artist's open script or run inference.

```powershell
$env:KYVEN_NUKE_EXECUTABLE = 'C:\Program Files\Nuke16.0v4\Nuke16.0.exe'
python -m pytest tests/test_nuke_runtime.py -q -p no:cacheprovider
```

It checks native Refine morphology against binary and Cattery soft-mask references, exported TIFF
guidance against the backend, faint background rejection, manual gray guidance, manual ROI,
legacy alpha-only repair, Inpaint creation/colorspace links,
Segment label migration, DLSS channel migration, UUIDs and script reopen. Without the environment
variable it is skipped. It requires an available NukeX interactive license and is separate from CI.

The separate Refine integration check uses a synthetic cached matte and float input alpha. It
verifies opt-in defaults, smooth ROI blending, unchanged alpha outside the ROI, image-edge behavior,
narrow ROIs, all refined output modes, trimap independence, upgrade/reopen, identical inference
payloads, unchanged cache bytes, and no inference request while adjusting integration controls.

Refine tile tests compare sparse and complete inference with a context-dependent synthetic model
for both providers, exact known 0/1, gray pixels at seams and image borders, narrow crops, full-crop
passes, cancellation, memory errors, invalid output and cache identity. CPU preview tests compare
each displayed RUN box and its trimap against actual inference inputs for Full/Auto/Manual modes.
A fresh subprocess confirms preview imports no Torch/Transformers. Licensed Nuke checks cover
explicit modes, legacy custom-size migration, CPU HTTP preview, Viewer compositing, updated counts,
frame changes, temporary-file cleanup, reopen, and suppressed Live inference in Tile Preview.
Slider checks cover preserved animated Context Padding, live square outlines matching every planned
edge (including fractional ROI, top-left Y orientation and last-edge alignment), one mask export
across repeated same-frame edits, explicit refresh, and frame invalidation. Cache checks cover
upstream edits, immutable guidance, morphology changes and the memory bound.
The simplified selector is checked for Tiles/Full Crop only, stable sizes across profile changes,
legacy Auto migration and preserved size/overlap values when toggling Full Crop.
Show Tiles is checked for default-off behavior, return to all seven normal output modes,
dropdown synchronization, preserved payload/snapshots, stale background completion and script reopen.
Interactive preview regressions check native yellow guidance before any HTTP response, immediate
trimap-slider changes without export, correctly premultiplied colors, a stable three-row preview
block during loading/success/error, preserved Nuke RAM cache and coalesced slider-event bursts.

## Documentation capture

The control reference can be rebuilt without model inference:

```powershell
& 'C:\Program Files\Nuke16.0v4\Nuke16.0.exe' --nukex -i -t scripts/document_nodes.py
python -m pytest tests/test_documentation.py tests/test_nuke_tooltips.py -q -p no:cacheprovider
```

Use a separate terminal process: the capture script creates nodes in its in-memory
script and ignores saved model preferences. It does not open an artist's script,
download models or submit jobs. It writes `docs/NODE_CONTROLS.md` and a private
capture report under `.runtime/documentation-capture/`. Conditional controls can
appear after changing modes; the task guides describe those.

The README's photographic examples run actual inference. Their separate
[capture workflow](EXAMPLES.md#reproduce-the-capture) requires installed models
and the DLSS runtime; WAFT also requires a licensed Nuke 16 process.

## GPU and release qualification

With the local Alpha Gen runtime and CUDA available, run
`python scripts/qualify_ltx_alpha_decode.py`. It decodes seeded latents with the
standard video VAE, interrupts a streamed decode after frame 350, and launches
a fresh worker with only the VAE and the saved samples. It compares all 700
192 × 128 half-float alpha EXRs pixel by pixel with the reference. For a short
full-resolution check, add `--width 1920 --height 1088 --frames 17`. The reference
pass allocates the full RGB sequence. Use these checks alongside the recovery
and streaming tests in `tests/test_ltx_decode_*.py` and `tests/test_ltx_streaming_decode.py`.

The AnyPaint contract suite runs without model downloads. It checks mask
inversion, operation validation, promptless removal, the eight-step noise schedule,
reference attention, both adapter precisions and restoration of known latents.
Run `python -m pytest tests/test_anypaint.py tests/test_generative_fill.py -q`.
The Nuke tests below also check retired model migration and input alignment.

With Nuke and MOSS installed, set `KYVEN_NUKE_EXECUTABLE` to the Nuke executable
and `KYVEN_TEST_ANYPAINT=1`. Run
`python -m pytest tests/test_nuke_runtime.py -k anypaint -q` for a real
promptless removal. Nuke exports the street plate and matte, the CLI runs
AnyPaint, and Nuke loads the result and compares protected samples and Source
alpha. The regular Nuke test checks the preset without running the model. On
Windows it also checks that open patch files can be replaced and that Read
paths are restored after an interruption.

Native Mage postprocessing checks use synthetic raw/matched cached patches and
verify independent Lab luminance/chroma control, exact outside-mask float Source,
Source alpha, signed grow/erode, ordinary Gaussian Blur and mask preview, unchanged
exported model pixels and generation payloads
and cached bytes, resolution-menu limits, legacy Base migration and save/reopen.
CPU tests verify Lab round trips, clean-context reference exclusion, degenerate
statistics, paired artifact restoration and catalog retirement. Run them with:

```powershell
python -m pytest tests/test_generative_fill_lab.py -q -p no:cacheprovider
$env:KYVEN_NUKE_EXECUTABLE = 'C:\Program Files\Nuke16.0v4\Nuke16.0.exe'
python -m pytest tests/test_nuke_runtime.py -k 'mage_live or generative_fill_mask' -q -p no:cacheprovider
```

See [ADR 0010](adr/0010-mage-live-compositing.md) for the separate real Mage/native
Nuke timing observation and its limits.

Native graph checks do not establish quality or memory usage of SAM, Refine providers, LaMa,
WAFT or DLSS inference. Before release, run short real sequences: current frame/ranges, cancel/retry,
model switching/unloading, settings changes, cache reuse, script reopen, unavailable runtime and
unwritable output. Verify CPU paths and the 4 GB baseline separately from optional RTX DLSS.
Check WAFT motion direction and DLSS reprojection on a moving sequence. Existing benchmarks
describe their recorded configurations.

DLSS has opt-in real-runtime tools in `scripts/qualify_dlss_guides.py` and
`scripts/qualify_dlss_temporal.py`; WAFT checks are described in
[its recovery guide](../development/waft/README.md).
