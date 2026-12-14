# Kyven project scope

Kyven is a local, Nuke-focused toolkit with three core product areas:

1. Segment — promptable image segmentation and SAM 2 video mask propagation.
2. Refine — trimap construction and ViTMatte alpha refinement.
3. Inpaint — source-and-mask object removal with LaMa.

An owner-requested optional DLSS reconstruction node is authorized by
[ADR 0002](docs/adr/0002-optional-dlss-worker.md) and its installation update
[ADR 0003](docs/adr/0003-managed-dlss-runtime.md). It uses a Kyven-managed Windows/RTX worker, external
motion and alpha/control guides. It cannot replace or weaken the core CPU/4 GB baseline.

## Architecture

The optional LTX video tools run on Kyven Server. [LTX Alpha Gen](docs/LTX_ALPHA.md) creates a foreground matte and [LTX Clean Plate](docs/LTX_CLEAN_PLATE.md) generates a full-frame background. Model Manager installs their shared worker and selected weights. [MiniMax H3 Inpaint](docs/MINIMAX_INPAINT.md) handles masked video edits through a separate local ComfyUI runtime.

The owner-requested standalone WAFT Cattery plugin is authorized by
[ADR 0008](docs/adr/0008-standalone-waft.md). It keeps its embedded models and
native Nuke Inference graph under `plugins/Cattery/WAFT/`, independent of the
Kyven server. Its complete folder remains portable back to Cattery.

Nuke is a thin host adapter. It exports frames, submits authenticated jobs to the local server,
polls progress, and reads durable cached results. The host-independent backend owns model loading,
validation, inference, cancellation, and atomic output writes. Backend modules must not import Nuke.

Model Manager can read the trusted local catalog before the backend is installed.
It launches the existing portable base installer and optional component installers
as external processes; installation and verification must never import Torch into Nuke.
If no compatible interpreter is available, the base installer downloads a pinned,
SHA-256-verified standalone Python into `.runtime/python`, without system registration.

Models are selected through a trusted catalog with pinned sources, expected sizes, SHA-256 hashes,
license metadata, and hardware guidance. Optional runtimes load lazily, and only the active model
should occupy accelerator memory.

## Product rules

- Keep Segment, Refine, and Inpaint independently usable.
- Preserve node UUIDs and cached outputs during node upgrades.
- Keep source media local and bind the server only to localhost with bearer authentication.
- Report progress and support cooperative cancellation for long operations.
- Keep output files usable after the server or model is stopped.
- Do not add unrelated tools or speculative product documentation without explicit approval.

Detailed behavior lives in `docs/SEGMENT.md`, `docs/REFINE.md`, `docs/INPAINT.md`,
`docs/DLSS.md`, `docs/NUKE.md`, and `docs/SERVER.md`.

Owner-requested optional Generative Fill is authorized by
[ADR 0009](docs/adr/0009-generative-fill.md). New nodes default to
[MOSS AnyPaint INT8](docs/MOSS_FILL.md). A separate Roto mask defines the generated
region during sampling. The live Nuke graph applies the original fractional alpha.
The verified Base, AnyPaint and DMD2 weights run in an isolated worker. Text
weights stay in RAM and individual projections can run on CUDA. Mage and FLUX.2 Klein remain available.
No ComfyUI installation is required. See [Generative Fill](docs/GENERATIVE_FILL.md).

Kyven Server schedules the optional video-only [Alpha Gen](docs/LTX_ALPHA.md) and
[Clean Plate](docs/LTX_CLEAN_PLATE.md) nodes. The two workers share local INT8 weights.
Alpha Gen follows the 57-frame temporal fusion reference. Clean Plate defaults to
49-frame windows and writes full-frame RGB, with temporal source color matching enabled by default.

The retired MOSS SFT + Edit experiment has unconfirmed adapter licensing.
Keep its files and cache identity separate from AnyPaint.

The owner requested optional FLUX.2 Klein 4B Base Q4 + LanPaint as a
commercial-use alternative. It shares the managed Generative Fill runtime and
uses native classifier-free guidance. Existing Base nodes retain their legacy selection.
