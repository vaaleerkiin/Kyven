# Point and planar tracking in Nuke

Open **Kyven → Tracking** in the Nodes menu. Choose **Point Tracker** to follow a feature such as a marker or a bolt. Choose **Planar Tracker** when several features share a flat surface, such as a roof or a screen. Both tools run a local tracking worker and export editable Nuke nodes.

The second socket, **Occlusion**, takes an animated exclusion matte. White excludes
foreground pixels and black leaves the plate available for tracking. Connect the
alpha of your foreground roto or a grayscale RGB-only mask. Both trackers read the
external matte on each run, including edits to the same Roto node. Keep the point's
reference pattern clear of the mask. While the point is covered, inspect its
predicted position and check the first measured frame after it reappears.

## Set up the shot

1. Connect the plate to **Source**. Choose a **Reference Frame** where the feature is sharp and visible. **Set to Current** uses the playhead.
2. Set **Cache Folder**. The field starts empty. **Cache Name** and **Version** identify the solve inside that folder. For example, a folder of `D:/shots/010/cache`, a name of `roof` and a version of `v001` give `D:/shots/010/cache/roof/v001/tracking.json`. Kyven creates its working folders and writes the input frames itself.
3. Choose **Range**. **Global** uses the project range and is the default. **Input** follows Source. **Custom** exposes First and Last. Include the reference frame in the range.
4. Choose **Method**. **Classical** runs on the CPU. **AI Hybrid** combines local tracking with the selected point model. Open **Model Manager** to install BootsTAPIR or TAPNext++. New nodes select AI Hybrid when the selected checkpoint is installed. **Process Resolution** sets the AI working size, with **Auto** using the model default.

Baking match-move and stabilize maps writes `matchmove.%04d.exr` and `stabilize.%04d.exr` in the version root. An explicit **STMap Folder** selects the destination for those exports. Worker inputs and temporary files use `_kyven_work` at that destination.

## Example 1 · Follow a marker through an occlusion

When the point reappears within the tracked range, Point Tracker checks nearby texture from the last visible frame before the gap and the first visible frame after it. If both estimates agree, it blends their positions across the gap. These frames still count as predicted. Include the reappearance in the render range to use this automatically.

![Fixed 3× close-up on the left, with the wider shot on the right as a pedestrian covers the blue roof vent.](images/demos/rooftop-point.gif)

[Watch MP4 · 1024 × 360](images/demos/rooftop-point.mp4)

**Watch the left window as the shoe clears the vent.** This fixed 3× crop magnifies the left rim and the tracked position together. The right window shows the pedestrian crossing the roof. The native Point Overlay square and label follow the saved trajectory and are rendered in black for this demo. The solve records frames **34–49** as predicted and resumes image measurements on **frame 50**. On the 27 measured frames, the median distance from an independent integer-pixel template match was **0.43 source pixels**, with a maximum of **0.69 px**. The position under full cover cannot be checked against a visible marker. [Full-frame Point Tracker render · 2048 × 1080 MP4](images/examples/rooftop-point.mp4)

Both examples use frames **15–57** from the ActionVFX practice clip `PF0018-01_Clip-1_REC709_2K.mp4`, decoded to a 2048 × 1080 sequence. NukeX 16.0v4 ran both solves with **Classical**, reference **15**, and an external animated **Occlusion** matte for the pedestrian. The point uses a **29 × 29** pattern and **129 × 129** search window. The GIF previews include all 43 source frames. The full-frame videos play at the source rate of **23.976 fps**.

### A controlled comparison

![Three frames from the Nuke tracking test. The square marks the reference on frame 2, its predicted position behind a full occlusion on frame 5, and the recovered measurement on frame 7.](images/examples/tracking-occlusion.png)

These are frames from the synthetic 320 × 200 regression plate. The texture moves 1.25 pixels to the right per frame. Frames 4–6 are fully covered. The boxes and X coordinates above were drawn from the saved solve. On frame 5 the trajectory continues, and on frame 7 the tracker measures the feature again. Independent motion behind a complete cover can still introduce drift on a real shot.

1. In **Point Tracker**, add a point and drag the center of its square onto the marker. Drag an edge to resize **Pattern** around a distinctive patch. **Search** sets the search window for classical matching. All active points can be viewed together on Source. **Q** toggles the Viewer overlays.
2. If a foreground object crosses the marker, connect its animated alpha to **Occlusion**. White excludes the foreground from measurements. For automatic placement, **Find Points in ROI / Matte** uses the reference area.
3. Click **Both Directions** to solve outward from the reference. Scrub across the cover and check **Measured (%)**. It reports the fraction of points supported by the image on the current frame. During a gap, surrounding features can support motion, and the solver can bridge missing measurements. For an exit from frame, check the last visible frame and the first frame back.
4. If the track drifts, select its row and run **Refine Track**. The second pass follows the existing trajectory with a stabilized crop of source pixels, starting from the reference. **Process Resolution** controls the crop size. **Apply Refine** switches the selected point between its base and refined track. The table shows **Yes** when refinement is applied. Hover over **No** to distinguish an unused refinement from one that has been switched off.
5. To correct a solved point manually, drag it on the frame that needs the edit. Use **Previous Edit** and **Next Edit** to review correction frames. **Clear Track** clears a selected result and keeps its reference point. **Delete Selected** removes the point as well.

For a match-move, choose **Tracker** under **Export** and click **Create Node**. Inspect the exported tracks in **KyvenTracker**. A **CameraTracker** export supplies user tracks for a subsequent camera solve.

## Example 2 · Track a roof and export the drawn Roto

![Tracked outline and inspection grid across the rooftop floor as the pedestrian and his shadow cross it.](images/demos/rooftop-planar.gif)

[Watch MP4 · 1152 × 576](images/demos/rooftop-planar.mp4)

**Watch the roof under the shoes and the moving shadow.** On reference frame 15, the seven-vertex shape covers the foreground floor from the left edge up to the base of the parapet. The black boundary follows the seven-vertex reference shape through the solved perspective transform. The interior grid uses the exported match-move **CornerPin** so you can judge alignment inside the shape. An external holdout excludes the pedestrian during the solve. The inspection grid is composited over the entire plate, including the shoes and shadow. The underlying plate retains the moving shadow. [Full-frame Planar Tracker render · 2048 × 1080 MP4](images/examples/rooftop-planar.mp4)

We compared **Affine** and **Perspective** on the same shape. Across 669 high-confidence patch matches at 38 distinct visible floor features, the 90th-percentile displacement error was **3.30 source pixels** for Affine and **0.62 px** for Perspective. The example uses Perspective. Its largest discrepancy in those samples was **1.39 px**. These checks cover visible, distinctive patches. Positions beneath the pedestrian come from the solved plane.

1. In **Planar Tracker**, choose a frame with a clear view of the roof. Draw a closed spline with the Viewer Roto tools. Include texture on the roof and keep buildings at other depths outside the shape. Connect a pedestrian matte to **Occlusion** if someone walks across it.
2. Enable **Auto-fit Surface** to place the four surface corners around the reference matte during tracking. **Edit Corners** lets you place them manually. The spline defines which image features to track. The four corners define the surface used for warping and export.
3. Choose a **Motion Model** and run **Both Directions**. Use **Translation** for a slide, **Similarity** for rotation and uniform scale, **Affine** for shear or independent scale, and **Perspective** for a changing view of a plane.
4. Play the shot on **Source**. The purple spline follows the solved motion. **Q** hides it for a clean comparison. For drift, click **Edit Surface** and drag the affected corner. An edit on the reference frame places that corner across the shot. An edit on another frame keys a local correction. Use **Apply Corrections** to compare, or **Remove Correction** to remove the edit at the current frame.
5. Choose **Tracked Roto → Create Node**. Open **KyvenRoto** and scrub. It contains the editable shape you drew with the solved motion. For a screen replacement, choose **Match-move CornerPin** instead and connect the prepared insert to the exported CornerPin.

The planar regression test gives a small reproducible example of area selection. Two halves of a plate slide in opposite directions. With frame 3 as reference, a spline on the left yields about +4 px of X motion by frame 5. Moving the spline to the right yields about −6 px over the same interval. [Nuke integration fixture](../tests/nuke/tracking.py)

## Choose an export

| Result you need | Available on | Create |
| --- | --- | --- |
| Editable feature trajectories | Both trackers | Tracker |
| Translate, rotate or scale a layer with the shot, or stabilize it | Both trackers | Match-move Transform or Stabilize Transform |
| User tracks for a camera solve | Point | CameraTracker |
| A four-corner perspective warp or its inverse | Planar | Match-move CornerPin or Stabilize CornerPin |
| The drawn contour moving with the plane | Planar | Tracked Roto |
| A UV warp for downstream compositing | Planar | Match-move STMap or Stabilize STMap |

Exports use short names such as **KyvenRoto** and **KyvenCornerPin**. Repeated exports get a numeric suffix. Create a fresh export after changing a solve. The standalone STMap conversion commands are hidden from the Tracking menu. Existing scripts containing those nodes can still open.

## Reuse a solve or start another version

| Situation | Action |
| --- | --- |
| Prepare input frames before solving | **Cache Frames** writes missing frames in the selected version. Tracking also prepares the frames it needs. |
| The upstream image or matte changed | **Refresh Frames**, then track again. |
| Reopen a saved result | Restore the same Source, mask inputs, Cache Folder, Cache Name and Version. Click **Load Tracked Result**. |
| Try a different setup and keep the previous solve | Click **New Cache Version**. Kyven keeps the reference setup and selects the next available version. |
| Open an older tracker panel | Select the node and choose **Kyven → Tracking → Upgrade Selected Tracking UI**. |

For the licensed terminal checks covering occlusion, directional tracking, corrections, exports and cache versions, see [Testing Kyven](TESTING.md#tracker-checks-in-terminal-nuke).
