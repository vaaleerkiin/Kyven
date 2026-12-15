# Troubleshooting

[Documentation home](README.md) · [Install](INSTALLATION.md) · [Nuke workflow](NUKE.md) ·
[Models](MODELS.md)

Start with the symptom below. Preserve the node Status text and `.runtime/server.log` before
restarting when you need to report a reproducible failure.

## Symptom index

- [An LTX model is missing or a video edit flickers](#ltx-video-tools)
- [Generative Fill runs out of memory](#generative-fill-reports-ram-graph-capacity-exceeded)
- [Segment cannot replace a confidence trimap on Windows](#segment-cannot-replace-a-confidence-trimap-on-windows)
- [Installer fails](#portable-installer-fails)
- [WAFT is missing or fails](#waft-is-missing-or-fails)
- [Server does not become ready](#server-does-not-become-ready)
- [Refine fails or returns the coarse mask](#refine-fails-or-returns-the-coarse-mask-unchanged)
- [Trimap is missing or incorrect](#trimap-output-is-missing-or-shows-only-the-input-mask)
- [CUDA or model loading fails](#cuda-or-model-loading-fails)
- [Processing ROI fails](#processing-roi-fails)
- [Mask contains black holes](#the-mask-contains-small-black-holes)
- [Read or cache is wrong](#read-or-cache-problems)
- [Inpaint has a rectangular color shift](#inpaint-result-has-a-rectangular-color-shift)

## LTX video tools

- **A node asks for a model.** Open its **Model Manager…**. Select the transformer and install, or open **Manual Setup** to see the file links and folders. Click **Verify Local Files** after placing the weights. [LTX setup](LTX_CLEAN_PLATE.md#model-manager)
- **Alpha Gen misses a fast hand.** Play the matte over a checkerboard. A rough mask can guide the crop. Inspect motion blur and correct the matte where needed. [Alpha Gen guide](LTX_ALPHA.md)
- **Clean Plate leaves an outline or shadow.** Include frames that reveal the background behind the subject and click **Process Frame Range**. Use **Output Mode → Source** to compare the original outline and shadow with the result. [Clean Plate guide](LTX_CLEAN_PLATE.md)

## Generative Fill reports RAM graph capacity exceeded

This is an inference memory allocation failure, before a patch is produced.
The managed runtime checks system RAM and pending device commit as well as VRAM.
The worker recognizes this error and retries once at a smaller working size when
**Retry Smaller After Memory Error** is enabled. Try Processing Resolution 512 or
256 and close unused memory-heavy applications if both attempts fail. Full details
are in `_kyven_work/worker.log` inside the selected cache version. Result mask grow/blur do not affect it.
After updating, unload the idle model or restart the server to load the new worker.

## WAFT is missing or fails

- Use Nuke 16 and restart after connecting `Kyven/hosts/nuke`. Look for
  **Kyven > WAFT SmartVector** or Tab > WAFT.
- Check that `plugins/Cattery/WAFT/` contains `cat.json`, `WAFT.gizmo`,
  `cattery_waft.py`, `WAFT.cat` and `WAFT_FP32.cat`. Both models are tracked by
  Git LFS. If missing or only a small text pointer, run `git lfs install` and
  `git lfs pull` from the repository root. Alternatively follow the
  [rebuild guide](../development/waft/README.md). Kyven's installer and Model
  Manager do not restore WAFT models.
- For Cattery discovery, the standalone path must be `.nuke/Cattery/WAFT/cat.json`,
  with no extra nested `WAFT/Cattery` level. Avoid keeping multiple WAFT installs
  on Nuke's plugin path.
- For memory errors, reduce Processing Resolution to 512, close other GPU tasks,
  or turn off GPU to use the embedded FP32 model. CPU rendering can be slow.
- Recreate WAFT after updating its gizmo; existing nodes retain their internal
  graph. Write **all** channels to EXR if vectors disappear after caching.
- Restarting Kyven Server does not repair WAFT: it runs inside Nuke's Inference
  graph. See [WAFT controls and limitations](WAFT.md).

## Portable installer fails

If Model Manager or `install.cmd` reports `The term 'Resolve-Path' is not recognized`,
run `git status -sb` and `git log -1 --oneline` in the Kyven folder shown in the error
to check your branch and revision. The updated `install.ps1` loads its built-in modules
from the running PowerShell installation. After updating, rerun `install.cmd` or
restart Nuke and retry in Model Manager. If a module still fails to load, keep the
module path and error message printed by the installer.

Double-click `install.cmd`, or run the installer from the repository root in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

The installer uses a compatible Python 3.10–3.13 if available and downloads a private Python 3.12 otherwise. To use a specific interpreter, pass its full path with `-PythonExe`. The installer does not need Git, administrator access, or an EXE
installer. Internet access is required for the first dependency and model download.

Choose the final repository location before installation. A Windows virtual environment contains
absolute paths, so after moving the Kyven folder, rerun `install.ps1` to rebuild or repair `.venv`.
It is safe to rerun after pulling an update; verified model files are reused. The installer targets
only legacy `kyven.exe` launchers from this repository and never terminates unrelated Python jobs.
Restart Nuke after installation so it starts the newly installed API revision.

## Server does not become ready

**Windows exit code 103** with `did not find executable` or `No Python at` means the
launcher in `.venv` cannot find its underlying Python. A running server can hide
this problem until the next restart. Pulling code leaves the local environment intact.

After updating Kyven, restart Nuke and click **Start Server**. Accept the repair
offer to install the base server dependencies and retry startup once. Processing a
shot will never initiate this installation on its own. If you set
`KYVEN_PYTHON_EXECUTABLE`, correct that path or remove the override first.

You can also close Nuke and run this command from the affected Kyven folder in PowerShell.

```powershell
.\install.cmd -RepairServer
```

The installer saves an unusable environment as `.venv.backup-*` before creating a
new one. It can download a verified Python and base dependencies. It leaves model
weights, LTX worker files and cached frames in place. If you also use tools with
optional packages in the old environment, select those tools in Model Manager and
use **Install Required Components**. Keep the backup until you have verified your tools.

For other startup problems, check the following.

1. Close Nuke completely and start it again.
2. Check `D:/Kyven/.runtime/server.log`.
3. Confirm that `D:/Kyven/.venv/Scripts/python.exe` exists.
4. In Nuke, choose `Kyven > Start Kyven Server`.

The Nuke adapter launches `python.exe -I -m kyven.server.bootstrap`. On Windows the bootstrap clears
the DLL directory inherited from Nuke before importing PyTorch; this prevents the common
`c10.dll` / `WinError 1114` startup failure.

The Nuke-managed server uses port `18788`. The adapter asks authenticated older servers on 8765-8769 or
18768-18787 to unload their models before starting the current server.
The Windows launcher now checks `netstat` once and contacts only ports that are actually listening;
it no longer waits through every historical port. While starting, the node Status shows the current
phase plus elapsed and timeout seconds. A failure includes the path to `.runtime/server.log`.

If Windows reports `WinError 5` while replacing a cached matte, update the Refine node. Current
nodes temporarily detach their internal matte/trimap Reads before reprocessing and restore the old
paths if the job fails or is cancelled. Atomic cache replacement also retries brief host file locks
for up to two seconds.

Server-backed nodes provide **Stop Server** and **Start Server** next to Status. Use them after updating
the repository if Nuke is still connected to code loaded before the update. Stop affects only the
authenticated Kyven service on port `18788`; it does not terminate Nuke or unrelated Python tools.

## Refine fails or returns the coarse mask unchanged

- Connect the original RGB image to the left Source connector (input 1) and a mask/trimap to the
  right Mask connector (input 0).
- Keep `Generate Trimap from Mask` enabled for a normal binary Segment or painted matte.
- Disable it only for a true three-state trimap: black background, gray unknown, white foreground.
- Copy an RGB-only matte or trimap into alpha with Shuffle or Copy before connecting it to Refine.
- Increase erosion/dilation to give ViTMatte a wider unknown edge region.
- Use Low Memory (512 px tiles) when VRAM is limited.
- After updating from an older API, restart Nuke so it launches the server on port 18788.

## Trimap output is missing or shows only the input mask

- Restart Nuke after updating, select the Refine node, and run
  `Kyven > Upgrade Selected Refine Node`.
- Connect the Mask input. The CPU-only trimap preview should appear without processing a frame or loading
  ViTMatte.
- With Processing ROI enabled, black outside the ROI is expected: ViTMatte did not receive those
  pixels. The refined-alpha output still preserves the coarse mask outside the ROI.
- Check the selected cache work directory for the trimap preview. Legacy nodes use `.runtime/nuke_cache/<node-uuid>/`.

## CUDA or model loading fails

If Model Manager reports `WinError 1114` loading `torch\lib\c10.dll`, open a fresh
Windows PowerShell from Start, go to the Kyven folder shown in the error and run
the following checks.

```powershell
.\.venv\Scripts\python.exe -I -c "import torch; print(torch.__version__, torch.version.cuda)"
.\.venv\Scripts\python.exe -I .\scripts\setup_sam2.py --check
$LASTEXITCODE
```

For a Point Tracker or TAPNet error, run `.\.venv\Scripts\python.exe -I .\scripts\setup_tracking.py --check`
and read `$LASTEXITCODE` immediately afterward.

An exit code of `0` means the SAM check passed in that shell. To finish core setup
there, run `.\install.cmd -Model none -RuntimeProfile full` and restart Nuke.
If the standalone import also fails, keep the full DLL error for diagnosis.

Run these commands outside Nuke:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
.\.venv\Scripts\kyven.exe models list --models-dir models
```

Use SAM 2.1 Tiny or Small on an 8 GB GPU. If `torch.cuda.is_available()` is false, verify the NVIDIA
driver and reinstall the runtime from `requirements/runtime-cu128.txt`.

If SAM 2 reports that it skipped mask-hole post-processing on Windows, rerun
`.\install.ps1 -Model none -RuntimeProfile full` in the Kyven folder. The installer
repairs the shared SAM package and checks native hole filling against a known mask.
To repeat both checks in the installed environment, run the following commands.

```powershell
.\.venv\Scripts\python.exe -I -c "from kyven.runtime_checks import check_sam2; check_sam2()"
.\.venv\Scripts\python.exe -m pip check
```

## Processing ROI fails

- Keep every positive point inside the enabled ROI.
- Reset the ROI if it no longer overlaps the input.
- During video propagation, points are read on `Key Frame`; make sure they are inside the ROI on that
  frame. The ROI itself may be animated and is sampled independently for every rendered frame.
- Reprocess after changing ROI; old cached mattes are not transformed automatically.
- Remember that Nuke Viewer Y coordinates are converted to top-left image coordinates by the host
  adapter.

## The mask contains small black holes

Enable `Fill Enclosed Holes` and reprocess the frame or range. Increase `Max Hole Area (px)` only
until the unwanted holes disappear; very large values may also fill intentional enclosed openings.
This cleanup does not expand the exterior edge. A SAM 2 warning about the unavailable optional `_C`
extension means upstream hole filling was skipped, but Kyven's own post-process still runs.

## Segment cannot replace a confidence trimap on Windows

If Status shows **Could not write mask output** and **WinError 5** while replacing `confidence_trimap.<frame>.png`, save the script and restart Nuke with the updated Kyven host. On reopen, Segment directs its internal Edge Guide Read to a display copy under `_kyven_work/trimap_display/`. Go to the failed frame and click **Process Current Frame** to verify the write.

If it still fails, check whether another Nuke session or external viewer has the named work file open. Close that Read and check write access to the selected cache version. Use **Create Result Read** to share the public matte sequence.

## Read or cache problems

If the input SQLite index is corrupt, Kyven quarantines it as
`_kyven_work/inputs.sqlite3.corrupt-<id>` (with any WAL/SHM files) and rebuilds the input inventory
as frames are prepared again. Source snapshots and rendered results are preserved. Process or
Cache Frames fills the missing inventory; Refresh Frames deliberately re-exports inputs.
Database locks, read-only folders and disk I/O failures are reported instead of being treated as
corruption. Resolve the competing writer or storage problem before retrying. Keep the quarantined
files until the new input cache works if diagnostics are needed.

The panel displays the exact cache directory for the current node. Use `Create Result Read` for
Segment/Refine or `Create Result Read` for Inpaint and DLSS only after processing succeeds. Both buttons copy
the active internal Read, including its frame range. If files were deleted externally, process again. After upstream edits, use **Refresh Frames** for the affected scope before processing. For DLSS setup and temporal artifacts, see the [DLSS guide](DLSS.md) and [temporal guide](DLSS_TEMPORAL.md).

For current Segment, Refine and Inpaint nodes, `Delete Node Cache` affects the selected `<Cache Folder>/<Name>/<Version>/` only.
`Delete All Kyven Cache` is limited to legacy `.runtime/nuke_cache` nodes; it does not remove
artist-selected cache roots, models, `.venv`, the authentication token, or source media.

### SMB interruptions

Keep **Cache Folder** set to the share. For transient network errors such as WinError 59,
64 or 121, progress shows the operation, path and retry number. A normal transfer gets up
to six attempts with waits of 0.25, 0.5, 1, 2 and 4 seconds. Windows may take longer
to return an in-progress call. Cancel can interrupt the waits. Check the share connection,
write and rename permissions, and free space on the share and in local temporary storage.

If generation finished and publishing failed, reconnect and process the same version,
range, inputs and settings with the same Kyven Server account on the same machine.
Keep the server's `%TEMP%/kyven-pending` folder until then. If TEMP points to a share,
Kyven uses `%LOCALAPPDATA%/Temp` for local staging. Kyven checks the network cache first,
then verifies matching retained files by SHA-256 before retrying publication. A successful
replay removes that copy. Missing or damaged files may require new inference.

For diagnostics, keep the Nuke console output and `.runtime/server.log`. LTX also attempts
to save `last-job.json` beside its cached inputs. Replacement is atomic per file. If a
disconnect prevents rollback of a sequence, preserve the `.kyven-*.tmp` backups named
in the log until the version is verified. Wait for successful processing before reading
the sequence from another workstation.

## Inpaint Result has a rectangular color shift

1. Upgrade the selected node with `Kyven > Upgrade Selected Inpaint Node`.
2. Delete that node's old cache; cached patches retain the transfer used when they were rendered.
3. Keep the Cattery-compatible default **Input Colorspace = Linear** and process again.
4. If the incoming pixels are in another space, select that exact Nuke colorspace. Kyven converts
   it to `sRGB` before LaMa and converts the result from `sRGB` back to the selected space.

Generated Patch is rebuilt from the live Nuke Source and never reads returned RGB outside the binary model mask. If a rectangular boundary is
still visible after a fresh render, confirm that Nuke is not displaying an older cached Read.

If an Inpaint node upgraded from commit `f490ff6` shows only **Model** and **Input Colorspace**, reload
the current Kyven plugin and run `Kyven > Upgrade Selected Inpaint Node` again. The upgrader detects
the surviving internal Inpaint graph and reconstructs every missing control without deleting it.

## Useful files

| Path | Purpose |
| --- | --- |
| `.runtime/server.log` | Latest server startup and inference output |
| `.runtime/server.token` | Local bearer token; do not share or commit it |
| `.runtime/nuke_cache/` | Legacy UUID-based caches; current caches are under the selected Cache Folder / Name / Version |
| `models/` | Verified model checkpoints |

When reporting a failure, include the Status text, the latest `server.log`, Nuke version, selected
model, and GPU model. Do not include private footage.
### Cannot find the HQ-SAM 2 primary config

Run `install.ps1` again to replace the standard SAM 2 package with Kyven's pinned HQ-SAM 2
runtime. Kyven ships its own pinned SAM 2.1 YAML files because the upstream HQ-SAM 2 wheel omits
them; do not copy configs manually into `.venv`.
