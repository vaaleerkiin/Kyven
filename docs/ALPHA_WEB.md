# Alpha Gen in a browser

Run several image sequences through [LTX Alpha Gen](LTX_ALPHA.md) without opening Nuke. The browser is a local client. Each shot starts as one temporal job on the usual Kyven Server.

## Start

1. Install Kyven and the [LTX Alpha Gen worker and weights](LTX_ALPHA.md#local-worker-setup). Existing installations can add the web dependencies from the checkout with `.\.venv\Scripts\python.exe -m pip install ".[alpha-web]"`.
2. Double-click `alpha-web.cmd` in the Kyven folder. The launcher connects to the managed server on `127.0.0.1:18788` or starts it locally. It opens the browser on port `18789` with a private session link. Running the launcher again opens the current session.
3. Keep the launcher window running. You can close the browser while jobs run. **Ctrl+C** in the launcher cancels its pending and running jobs and closes the web adapter. The shared Kyven Server remains available to Nuke. Only submitted **Overnight** renders have a persistent queue. Completed EXRs stay on disk.

When updating from the streaming VAE release (`eb6af30`), refresh the same tab to get the new layout without interrupting an active queue. **Watching** measures time since the browser started observing the job. The running web adapter needs a restart to provide project saving and server timing. **Let all renders finish** before pressing **Ctrl+C** in its launcher and starting `alpha-web.cmd` again. Keep a copy of any unsubmitted paths and settings before restarting. Only submitted Overnight jobs return automatically.

The launcher installs a missing OpenColorIO 2.4.2 wheel in Kyven's private `.venv`. If **OpenColorIO is unavailable** persists, check the launcher for errors. Offline machines can install the matching wheel into `.venv` manually and click **Reload Profiles**. Until then only sRGB and Linear Rec.709 are available.

Use `alpha-web.cmd --port 18790` if another application occupies the web port. With `--no-browser`, copy the private link from the file named in the console into a browser on the same machine. The link gives access to the local adapter, so keep it private. The Kyven Server bearer token stays in Python.

## Arrange the workspace

The grey workspace puts **Shots** on the left, the **Viewer** in the centre and the **Inspector** on the right. Toggle either side pane in the top bar. Drag a divider to resize a pane or double-click to reset its width. Press **F** outside a text field to expand the viewer and **Esc** to restore the panes.

## Open or save a project

Paste the shared **Output Folder** path in **Shots** and press **Enter** or click outside the field. Kyven uses one `kyven.project.json` file in that folder.

When starting from a restored Overnight queue, check the selected master, Overnight settings and output path. Click **Save** once to create the project and enable autosave. If that folder already contains a project, use **Open** to review it or choose a separate folder for the current list.

* **Open an existing project.** In an empty tab, Kyven loads it automatically. If you already have shots, Kyven asks before replacing the list. Click **Open** to reload the saved version.
* **Save a copy.** With shots in the list, choose a new output folder. Kyven saves the list and settings there, including per-shot output overrides. Check those overrides before rendering. Paths still point to the original media, and existing EXRs stay where they were rendered.
* **Save edits.** Kyven saves after a short pause. Click **Save** or press **Ctrl+S** to save immediately. Wait for **Saved** before closing the tab or switching computers. On a network share, edit from one workstation at a time.

Opening a project never starts a render. **Done** records the saved shot status. It does not check whether the EXRs are still present or intact. [Overnight](#overnight-renders) verifies rendered files and keeps its recovery queue separately on the rendering machine.

## Add shots

Paste absolute source paths into **Sequence Paths**, one per line, and click **Add Shots** or press **Ctrl+Enter**. In Windows Explorer, select several folders or frames and choose **Copy as path**. Paste the entire selection. The browser removes the surrounding quotes from each line. All other path fields also accept a single quoted path.

```text
D:\shots\sh010\plate.####.exr
D:\shots\sh020\beauty.%04d.png
D:\shots\sh030\camera.1001.tif
```

A folder adds its numbered image sequences without descending into subfolders. A numbered frame finds its sequence. An unnumbered image added by file path is a still. Paths must be accessible to the local processes, including mapped drives and UNC shares. No media is uploaded to an external service.

Select a row to edit it. Check the first and last frames, FPS and input space. The range is inclusive. A gap fails that shot and the queue continues. Narrow the range or supply the missing files before retrying.

* **Color Space** controls the input interpretation. The initial format preset assumes Linear Rec.709 for EXR and sRGB for PNG, JPEG and TIFF. Choose a shared default before adding shots or set it per row afterward. Use the magnifying glass to search the current configuration. Try `sony`, `slog3 cine`, `logc` or `acescg`. Select the exact profile for the camera's recording curve and gamut. The built-in Sony choices include S-Log3 with S-Gamut3 or S-Gamut3.Cine and their Venice variants. For S-Log2, load a project config that provides it, such as ACES 1.2, and search for `slog2`.
* **OCIO Configuration** accepts an absolute local path to a trusted project `.ocio` file. The default is the built-in ACES 1.3 Studio configuration. Active scene spaces are converted to linear Rec.709, then encoded with the sRGB transfer for model PNGs. The native sRGB option passes through already encoded RGB. Viewer looks are excluded. Masks and matte values receive no color transform.
* Source EXRs require a flat, full-frame, single part with full-resolution HALF or FLOAT R, G and B channels. Export multilayer plates to a compatible RGB pass first if the channels are named differently. All frames in the shot must have the same size.
* **Manual ROI** supports drawing on the source or entering left, top, right and bottom in pixels from the top left. Right and bottom are exclusive. **Auto Crop by Alpha** uses a separate guide or the embedded alpha. A mask template such as `mask.####.exr` follows source numbering. A literal mask file applies to every frame. Positive alpha defines crop support. An empty guide uses the full frame. **Show Area** previews the current frame until a range is prepared, then shows the union over the range.

## Share settings across shots

Select a pending shot and check **Use as Master** at the top of its settings. This immediately replaces the shared settings on **all pending shots**. The **Master** badge identifies the source. Edits to the master also apply to new imports. Queued, running and completed renders keep their settings.

* **Shared** settings include Color Space, OCIO Configuration, FPS, Working Long Edge, Crop Mode, Padding, Temporal Window, Temporal Overlap, Frame Hold, Seed and Split Long Shots. Manual ROI copies the same pixel coordinates to each shot. Check that the rectangle intersects every source if resolutions differ.
* **Per-shot** settings include the source path, name, frame range, mask path, output folder override, version and overwrite permission. Auto Crop uses each shot's own mask or source alpha.

Click **Edit Master** on any linked shot to return to the shared controls. To switch masters, check **Use as Master** on another pending shot. Unchecking the master or removing it leaves the copied values in place and unlocks individual editing. Refreshing the same browser tab keeps the master selection and the imported shots.

For a one-time copy with no master, **Copy Sampling to All** shares FPS, Working Long Edge, Temporal Window, Temporal Overlap, Frame Hold, Seed and Split Long Shots. See [Temporal Fusion settings](LTX_ALPHA.md#temporal-fusion-settings) for the workload calculation and defaults.

**Frame Hold** offers ×1, ×2, ×3, ×4 and ×8. To compare ×3 and ×4, render the same moving range into separate versions with **Render Shot**. At a window of 145 and 50% overlap, 73 source frames use two windows at ×3 and three at ×4. Both versions write 73 EXRs.

## Render and review

Set **Output Folder** for the batch. The selected shot can override this folder, name and version under **Output**. With root `D:\mattes`, shot `sh010` and version `v001`, the first output is `D:\mattes\sh010\v001\alpha.1001.exr`. The output is a single raw half-float A channel with the original frame size and numbering.

**Play** or **Space** in the viewer plays and pauses an image sequence at the shot's target FPS. **Loop** is on by default. Turn it off to stop on the last frame. Drag the slider or enter a frame number to seek. Playback uses smaller previews in a bounded browser cache. Large plates or slow storage may play below the target FPS while the previews load. Missing frames stop playback. Pause for a higher-resolution PNG preview. Playback does not run inference or write output files.

**Render Current Frame** pauses playback and sends only the displayed frame to Kyven. The original range stays available for **Render Shot** and **Run Queue**. A single-frame matte can differ from a full render because it lacks the surrounding temporal context. It writes to the same output sequence. Choose a new version or enable **Overwrite Existing EXRs** before rendering the full shot over that frame.

**Run Queue** runs pending shots, including retries. **Render Shot** runs only the selection. Use the stop button beside a job to cancel it, or **Cancel All** to cancel the batch.

The progress area above the viewer shows the last reported stage. **Elapsed** tracks time on the job. **Unchanged** tracks time since the stage or progress last changed. **Web reply** shows how recently the local web server answered the browser. A recent reply confirms the connection only. GPU work can continue for several minutes between updates, especially during decoding.

**Cache Frames** prepares and verifies model inputs without inference. **Refresh Frames** forces a rebuild. Rendering prepares inputs automatically. The adapter writes its input PNGs and receipts in `_kyven_work/alpha_web` under the version. Custom OCIO configurations may reference external LUTs, so the adapter rebuilds those inputs on each run. Allow room for the input cache and the usual LTX worker scratch.

Scrub a frame and switch between **Source**, **Alpha**, **Source + Alpha** over a checkerboard and **Cutout** over black. These are scaled browser previews. Use the copy button beside the output path to paste the sequence into a Nuke Read set to raw. Creating Read or Keymix nodes and installing models through Model Manager remain Nuke operations.

## Split long shots

Enable **Inspector → Sampling → Split Long Shots** to start a long shot in sections immediately. It is off by default. This choice is saved per shot and follows **Use as Master**. **Render Current Frame** and shots at or below **Max Frames** still run whole.

* **Max Frames** caps each section at 200 source frames by default, including overlap. The range is 32 to 100,000. Kyven balances the sections so the last one has enough context. It aligns their starts to the eight-frame latent grid when the cap and overlap allow.
* **Shared Frames** defaults to 40 source frames. Choose at least 8 and at most one third of the cap to avoid three-way overlaps. Both settings count frames before **Frame Hold**. **Temporal Window** and **Temporal Overlap** still control the sampler inside each section.
* **Sections and blend ranges** shows the actual frame numbers. Click a blend range to view its center. For frames 1001–1693, a cap of 200 with 40 shared frames gives five sections. A cap of 208 gives four. The workload totals include repeated frames.

Each section runs sampling and VAE decoding independently with the same settings and shot-wide crop. Kyven verifies the parts before combining them into one EXR sequence at the original frame numbers. With 40 shared frames, the first six use the earlier section, the last six use the later section and the central 28 smoothly blend two mattes **of the same source frame**. Independent passes can disagree on hair or fast edges. Check joins in motion and prefer longer sections when practical. Split can reduce memory use for a long sequence. It adds repeated work and a single large sampler window can still exhaust memory.

Split works on its own with no stall timer or persistent queue. Add **Overnight** for restart recovery, the watchdog and saved-sample retries. After a confirmed timeout or memory failure, Overnight may retry a planned split once with a smaller cap, keeping the shared frame count. It stops if it cannot shorten the sections. **Recovery** and the updated section ranges identify that retry.

## Overnight renders

Enable **Overnight** beside **Output Folder** before submitting new renders. The default is off. This mode works with the usual Kyven Server and leaves the worker, VAE and sampling settings unchanged.

1. Start with **Render Shot** on one representative full-length shot. Check its time, available local and output storage, and the final **verified** count. Keep the workstation awake and network drives connected. For example, 700 frames at Frame Hold ×4 on a 1920 × 1088 canvas require about 65.4 GiB for the temporary float RGB guide alone. Reserve space for the input PNGs, intermediate results and original-size EXRs as well.
2. Set **No progress (min)** above the longest normal period without a status update. The default is 60 minutes. The timer watches a running server job's reported progress and stage. Time spent waiting in the server queue does not count. A long decode can be busy even if progress is static. A timeout requests cancellation and waits for confirmation.
3. Unless you [plan a split](#split-long-shots), **Run Queue** tries each full shot first. A decode memory failure with saved samples triggers one more attempt to decode the same range before splitting. Only a confirmed timeout cancellation or a memory failure enables shorter sections for that shot. A normal completion goes straight to verification. A user cancellation, missing input, invalid setting, or uncertain server status never starts automatic recovery.
4. Recovery preserves the resolution, Frame Hold, window, overlap, seed and FPS. Auto crop uses the same full-shot union for every section. For long shots, the first recovery pass uses up to 96 source frames per section plus 24 frames of context on each side. Adjacent sections share 48 source frames. The outer eight frames on either side provide context and the middle 32 blend matching frame numbers with a smooth transition. Short ranges use smaller overlaps. If necessary, long ranges can retry with a 48-frame core. Shots shorter than nine frames stay whole. **Split** identifies recovered shots for visual review. The matte can differ near joins.
5. Kyven checks the range, manifest, file hashes, full source dimensions, single half-float A channel and finite coverage between 0 and 1. It checks each recovery section before assembling the final sequence and checks the published EXRs again. A failed shot shows its error and the queue proceeds to the next shot. Verification checks file integrity. Review the matte visually for quality.

After an unexpected interruption, reopen `alpha-web.cmd` from the same checkout with the same port. The local queue file in `.runtime/alpha-web.queue.json` (port-specific for other ports) contains paths, settings, job IDs and results. The launcher reconnects to the saved server job when possible and can reuse completed sections. Keep prepared inputs and `_kyven_work` intact. If submission or cancellation cannot be confirmed, check the server before retrying and select a new output version. Explicit cancellation, including **Ctrl+C**, does not schedule another attempt. The queue cannot recover a failed GPU driver, wake the machine, or guarantee a finish time.
