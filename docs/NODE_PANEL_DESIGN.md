# Kyven node panel design guide for Nuke

Use Alpha Gen as the reference for shared controls and Segment as the reference for the header. Place the logo on the left, the node name beside it, and the selected model or active method below the name. Update the subtitle when the selection changes.

## Main tab order

| Section | Contents |
| --- | --- |
| **Model** | Model selection, model settings, and **Model Manager…**. For a fixed LTX adapter, show the model name in the header and provide the manager button. |
| **Node settings** | LTX panels show **Prompt**, **Processing Area**, and **Sampling** in that order. Alpha Gen starts with **Processing Area**. Segment shows points and the ROI, Refine shows tile and trimap controls, and the trackers show reference points or a surface. |
| **Frame Range** | Use **Range** to select the frames. With **Custom**, **First** and **Last** are both inclusive. |
| **Process** | Place **Process Current Frame**, **Process Frame Range**, and **Cancel** directly below the range. In Segment, **Process Frame Range** tracks the object from the keyframe to both ends of the range. Point Tracker and Planar Tracker provide solve direction controls here. |
| **Output** | **Output Mode** switches the node output. This section also holds result settings and a button to create a Read node when the tool writes results to disk. |
| **Cache** | Most new nodes start with an empty **Cache Folder**. **Cache Name** defaults to the node name, and **Version** starts at `v001`. Nodes that prepare input frames also show **New Cache Version**, **Cache Frames**, and **Refresh Frames**. |
| **Status** | Show the current operation status and server controls for nodes that use the local server. |

Files are written to `Cache Folder / Cache Name / Version`. **Cache Frames** prepares missing input frames. **Refresh Frames** rewrites inputs for the selected frames after changes to the comp. **New Cache Version** creates the next available version. The selected folder, name, and version are preserved when the script is reopened.

WAFT processes frames in Nuke. Map and track converters retain their bake and export commands. Writing maps to disk uses the same three cache fields. See the [node panel comparison](NODE_PANELS.md) for screenshots from Nuke.

## Shared LTX controls

- **Working Long Edge** sets the working size. A short help message appears below the menu. Clean Plate also offers **Native** to preserve the source pixel grid.
- **Crop Mode** in Alpha Gen and Clean Plate lists **Full Frame**, **Auto Crop by Alpha**, and **Manual ROI** in that order. **Show Area** sits beside the menu. The current frame and source dimensions appear below.
- **Auto Crop by Alpha** uses the combined alpha bounds across the frame range. **Manual ROI** exposes an editable rectangle in Source coordinates. In both modes, **Context Padding (px)** expands the rectangle within the frame.
- **Sampling** starts with **Temporal Window**, **Custom Window (frames)** when **Custom** is selected, **Temporal Overlap**, and **Seed**. Adapter-specific controls follow.
- **Create Result Read** opens the cached sequence in a Read node. Alpha Gen outputs a matte and Clean Plate outputs processed RGB. MiniMax H3 has its own **Edit Method**, **Crop to Input Alpha**, and temporal window choices.

## Implementation and verification

The logo occupies 28 × 28 Qt logical pixels. The node name uses bold text at Nuke markup size 5 and color `#dce9f2`. The model subtitle uses Nuke’s default text size and color `#91a3b0`. Group header markup lives in `hosts/nuke/kyven_nuke/branding.py`. Section headings occupy a separate line in bold uppercase text at `#9fc7e8`. Parameter labels, menus, buttons, and icons use Nuke’s native styling. Start and cancel controls sit in **Process**. **Cancel** is available while a server job is running.

`hosts/nuke/kyven_nuke/panel_layout.py` defines the shared order and header. Call `apply(node)` after creating the controls and when upgrading a saved group. Use the same label, units, tooltip, and Nuke knob type for the same action. Preserve internal names and values that existing scripts may reference.

`hosts/nuke/kyven_nuke/ltx_controls.py` contains the shared LTX controls, area preview, and migration for saved crop settings. Use `_section_markup` for section headings and `STARTLINE` to align related buttons. Put parameter help beside the relevant control or in its tooltip.

After a change, test a new node and reopen a saved script. Compare the processing bounds shown in the Viewer with the bounds sent in the request. To verify the layout visually, capture the contents of the main tab with Qt `QWidget.grab()` at the same width and display scaling as Alpha Gen. For the current gallery, use 610 logical pixels at 150% scaling, which gives a 915-pixel-wide image. Save the **Current** screenshot at its original resolution. The gallery applies the same scale to every screenshot and lets readers scroll wider archived panels horizontally.
