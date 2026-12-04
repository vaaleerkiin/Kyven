# Portable Windows installation

For Mage Generative Fill, select **14** in `install.cmd`, or run
`install.cmd -Model mage-flow-edit-turbo-q6`. Mage-only setup installs the
lightweight base and private Mage environment without PyTorch or SAM. In Nuke,
Generative Fill defaults to Mage; **Install / Repair Model** prepares its
complete runtime and verified weights. Start at Processing Resolution 512,
Color Matching Lab, Grow / Erode 0 and Mask Blur 0. See [Mage](MAGE_FILL.md).

[Documentation home](README.md) · [Nuke workflow](NUKE.md) · [Models](MODELS.md) ·
[Troubleshooting](TROUBLESHOOTING.md)

Kyven is installed inside the repository folder. It does not require an EXE installer,
administrator access, registry changes, or a system-wide Python environment.

## Requirements

- Windows 10 or 11;
- no separate Python installation is needed; a private Python 3.12 is downloaded if necessary;
- a compatible NVIDIA GPU and driver for practical GPU inference (Segment, Refine and Inpaint support CPU fallback; optional DLSS requires Windows and an NVIDIA RTX GPU);
- internet access for the first dependency and model download;
- Foundry Nuke for the current host adapter.

## What is ready after checkout

| Tool | Included in the repository | Setup before first use |
| --- | --- | --- |
| [Segment](SEGMENT.md) | SAM 2 segmentation and video tracking | Install a SAM 2 variant in Model Manager. |
| [Refine](REFINE.md) | Trimap preparation and matting providers | Install a matting model such as ViTMatte Small. |
| [Inpaint](INPAINT.md) | LaMa object-removal providers | Install a LaMa model such as LaMa ONNX Fast. |
| [Generative Fill](GENERATIVE_FILL.md) | Mage and FLUX masked editing workers | Choose a model and click **Install / Repair Model**. Mage is the factory default. |
| [Point Tracker](TRACKING.md) | Point tracking, per-point refinement and native Nuke exports | Choose **Classical** for CPU tracking. For **AI Hybrid**, install BootsTAPIR or TAPNext++ through Model Manager. |
| [Planar Tracker](TRACKING.md) | Surface tracking, corner corrections and warp exports | Choose **Classical** for a CPU solve. **AI Hybrid** uses the same optional tracking models as Point Tracker. |
| [WAFT SmartVector](WAFT.md) | Cattery gizmo and two embedded models | Fetch the Git LFS models when cloning, or use the ZIP with models included. Connect the plugin path and restart Nuke 16. |
| [DLSS](DLSS.md) | RTX reconstruction worker, shim and runtime metadata | On Windows with NVIDIA RTX, install **Kyven DLSS Runtime** in Model Manager. |
| [LTX Alpha Gen](LTX_ALPHA.md), [Clean Plate](LTX_CLEAN_PLATE.md) and [LTX Inpaint (Beta)](LTX_INPAINT.md) | Shared private CUDA worker for temporal mattes and masked RGB edits | Open **Model Manager…**, choose a precision and paste a Hugging Face read token. **Manual Setup** gives a download link and destination folder for each file. [LTX setup](LTX_CLEAN_PLATE.md#model-manager) |

For WAFT alone, skip the server environment installer and connect the Nuke plugin
path described below. DLSS uses Windows/RTX and the server environment; its NVIDIA
component is not stored in Git. Full preview bundles can include it, while plain
clones download the pinned component during managed runtime installation.

## Install

### Download ZIP

Choose **Code > Download ZIP** on GitHub and extract it into a permanent writable
folder. **Include Git LFS objects in archives** is enabled for this repository,
so both WAFT `.cat` models are included as actual binaries. End users do not need
Git or Git LFS for this route.

### Clone with Git

Install Git LFS, then run:

```bash
git lfs install
git clone https://github.com/vaaleerkiin/Kyven.git
```

Both WAFT models download during cloning. For an existing clone:

```bash
cd Kyven
git lfs install
git lfs pull
```

If `GIT_LFS_SKIP_SMUDGE` was enabled, run `git lfs pull` to fetch the model
binaries. A `.cat` file should be about 124 or 244 MiB, not a small text pointer.

### Configure Nuke and install through Model Manager

1. Clone or extract Kyven into its final writable folder. No separate Python
   installation is required.
2. Add the plugin path to your `.nuke/init.py`:

```python
import nuke

nuke.pluginAddPath("D:/Kyven/hosts/nuke")
```

3. Restart Nuke and open **Nodes > Kyven > Model Manager**. The panel opens even
   before `.venv` or the server exists.
4. Select a model and **Install Selected**. Missing base components, the model's
   runtime and its weights install in order. Setup stays asynchronous and can be
   cancelled. Runtime changes wait for active processing to finish.

**Kyven Base Runtime** includes OpenCV for Classical point and planar tracking
and OpenEXR for map exports. These tools run without model weights. The server
also uses SciPy to blend the edges of FLUX removal patches. After setup, the
manager reopens with the full server catalog, including DLSS. **Install Required
Components** sets up only dependencies for a selected model without downloading
its weights. If no compatible Python is found, setup downloads a pinned standalone
Python 3.12, verifies its size and SHA-256, and extracts it into `.runtime/python`.
It does not register Python or modify system PATH. Existing Python 3.10-3.13
interpreters remain supported, including an explicit `-PythonExe` override.
Generative Fill installs the selected backend's private environment, generator,
Qwen encoder and VAE through the same manager. Mage and FLUX have separate
dependencies; no console command is required.

Replace `D:/Kyven` with the actual repository location. Kyven discovers its root
from that plugin path; setting `KYVEN_ROOT` is normally unnecessary.

### Optional installation outside Nuke

`install.cmd` or `powershell -ExecutionPolicy Bypass -File .\install.ps1` uses the
same installers. Press Enter for SAM 2.1 Small and ViTMatte Small. Choose **14**
for Mage Generative Fill (about 7.69 GB bundle), or **12** for FLUX (about 10.83 GB).
Recorded qualification used an 8 GB GPU and 32 GB RAM; see [backend details](GENERATIVE_FILL.md).
The installer prints the Nuke plugin path at the end.

## Standalone WAFT SmartVector

The complete local/release package includes `plugins/Cattery/WAFT/` with both
`WAFT.cat` and `WAFT_FP32.cat`. The same `hosts/nuke` plugin path above registers
WAFT; restart Nuke 16 and choose **Kyven > WAFT SmartVector**. It uses native Nuke
Inference without Kyven Server, a separate Python environment or a Model Manager download.

Both deployed models are versioned with Git LFS. Install Git LFS before cloning
to receive them automatically. For an existing checkout, run `git lfs install`
and `git lfs pull` in the repository root. A ZIP must include the actual `.cat`
files rather than LFS pointer text. The standard Kyven installer and Model Manager
do not manage these models; see [WAFT](WAFT.md) for checks and recovery.

For standalone Cattery installation, copy the complete `plugins/Cattery/WAFT/`
folder into `.nuke/Cattery/`, preserving `cat.json` directly inside `WAFT/`.
For deployment, ship the complete plugin folder with its models and license;
`development/` is unnecessary. See [WAFT setup and workflow](WAFT.md).

## What is created

| Path | Contents |
| --- | --- |
| `.runtime/python/` | Automatically downloaded private Python, verified archive and bundled licenses |
| `.venv/` | Private Python, PyTorch, SAM 2, ViTMatte, and ONNX Runtime |
| `models/` | Selected checkpoints verified by size and SHA-256 |
| `.runtime/pip-cache/` | Reusable installer download cache |
| `.runtime/server.token` | Private local bearer token |
| `.runtime/server.log` | Latest server output |
| `.runtime/nuke_cache/` | Legacy UUID-based node caches; current artist-selected caches live under Cache Folder / Name / Version |

Nothing is added to the system `PATH`, and the installer intentionally does not edit Nuke's
`init.py`.

## Update

Pull or replace the repository files and restart Nuke. In Model Manager, use
**Install Required Components** on **Kyven Base Runtime** or a selected model to
verify/install its requirements. Existing verified checkpoints and downloads are
reused. The optional `install.cmd` route remains available. Update older
Groups from the Nodes menu:

- `Kyven > Upgrade Selected Segment Node`;
- `Kyven > Upgrade Selected Refine Node`;
- `Kyven > Upgrade Selected Inpaint Node`;
- `Kyven > Upgrade Selected DLSS Node`.

These operations preserve node UUIDs and cached results. Upgrading Inpaint also adds the current
shared Cache controls without deleting an existing result sequence.

## Move the repository

A Windows virtual environment stores absolute paths. If the Kyven folder is moved,
update `nuke.pluginAddPath(...)` in `init.py`, restart Nuke and open Model Manager
to install missing components. The standalone installer can also prepare the new location.

## Unattended model selection

```powershell
.\install.ps1 -Model sam2.1-tiny
.\install.ps1 -Model sam2.1-small,vitmatte-small-composition-1k
.\install.ps1 -Model hq-sam2.1-large
.\install.ps1 -Model vitmatte-base-distinctions-646
.\install.ps1 -Model lama-2025jan-onnx
.\install.ps1 -Model big-lama-native
.\install.ps1 -Model flux2-klein-4b-q4-lanpaint
.\install.ps1 -Model mage-flow-edit-turbo-q6
.\install.ps1 -Model none
```

The full Windows installer sets up pinned PyTorch and a checksum-verified HQ-SAM 2
wheel shared by SAM 2.1 and HQ-SAM 2.1. The wheel includes `sam2._C` for 64-bit
CPython 3.10–3.13. Installation tests hole filling on the CPU and on the GPU
when CUDA is available. It also exercises the video memory attention layer on
CUDA. Model Manager checks the installed wheel revision when opening the model
runtime. The release includes the compiled extension, so artists
can install it without Visual Studio or the CUDA Toolkit.

The shared environment uses one `opencv-python` package. Updating Kyven repairs
older headless OpenCV installs and restores the declared dependencies of any
previously installed TAPNet runtime. Model Manager installs TAPNet on demand for
BootsTAPIR or TAPNext++. Classical tracking uses the base environment.

FLUX Generative Fill resolves dependencies in a separate environment and can reuse
core PyTorch without replacing core Transformers. Mage uses its own lightweight
environment and native executables, without installing PyTorch or SAM. Git is not
required for these pinned bundles. Runtime verification checks the selected
backend and its SciPy/OpenCV compositing dependencies.

### Rebuild the SAM 2 wheel

The shipped Windows wheel was built in an x64 Visual Studio 2022 developer
shell with CUDA Toolkit 12.6 and Git available to apply the included attention
patch. To rebuild it, use a separate build environment
with Cython 3.2.4, setuptools 80.9.0 and wheel 0.45.1. Set `CUDA_PATH` to the
toolkit and run `python native/sam2_components/build_wheel.py`. The builder
verifies the pinned upstream source archive and writes the wheel into
`requirements/wheels`. Record the rebuilt wheel's SHA-256 in
`scripts/setup_sam2.py` and run `python -m pytest tests/test_sam2_components.py tests/test_sam2_attention.py`
in the installed runtime.

## Install or remove models from Nuke

Model Manager can prepare the base environment even before the server exists and
installs any catalog-declared runtime required by a selected model:

1. Open `Kyven > Model Manager...`, or press **Model Manager...** in a Kyven node.
2. Choose **Install Selected** and select a catalog model.
3. Keep the progress window open while any required runtime is installed, Kyven Server restarts,
   and the checkpoint reaches checksum verification.
4. Press **Refresh Models** in an open node if its list was created by an older Kyven version.

Choose **Remove Selected** to reclaim disk space. Removal waits for active processing, unloads only
the selected provider, and leaves source media, rendered node caches, and other models untouched.
The manager never accepts arbitrary URLs: model files and runtimes use only the pinned,
commercially approved catalog.

For optional RTX reconstruction, install **Kyven DLSS Runtime** from Model Manager and follow the [DLSS setup guide](DLSS.md#setup).

See [Model selection](MODELS.md) for VRAM guidance and [Troubleshooting](TROUBLESHOOTING.md) if the
server or CUDA runtime does not start.

LaMa ONNX first-use setup installs the lightweight base runtime. Model Manager verifies
single-file model size and checksum before showing it as installed. Install Selected
can verify and repair an existing model download.
