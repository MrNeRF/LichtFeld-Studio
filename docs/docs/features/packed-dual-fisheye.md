# Packed dual-fisheye video in Capture

Open the original video in Capture. For a single video track containing two square lens views, **Source → Lens layout** offers the layout that matches the coded frame dimensions. Capture expands the options when the initial preview looks like two fisheye views. Select **SbS** (side by side) or **T/B** (top and bottom) to confirm the layout and see both lenses in the timeline and previews. For **T/B**, use **Swap** if the displayed order differs from the order in your calibration. Changing the layout or order resets the range and masks and detaches the existing calibration. Choose **Original** to view the unmodified frame. Recent files reopen in the original view, where you can choose the packed layout again.

Range, Mask and frame export use the two separate lens views. You can inspect and export the frames before attaching calibration. **Start SLAM** estimates the rig calibration if no calibration file is supplied. The estimate assumes opposite-facing lenses and needs a moving camera with sufficient visual features. SbS and T/B describe pixel layout only. For a different rig geometry, such as forward-facing stereo, provide a matching calibration JSON. A measured calibration also helps when automatic calibration fails.

Choose a `lichtfeld-rig-v1` JSON with two `cameras` entries in the order shown in Capture. Both entries use the same physical `stream_index`. Include `profile_id`, `sensor_from_rig_rotation`, `sensor_from_rig_translation`, and an inline `lens_calibration` for each entry. The lens dimensions and camera matrix describe each cropped view in coded pixel coordinates. Supported inline models are `ThetaPolynomial4`, `ThetaPolynomial5Tangential`, and `Insta360Unified`. Use the measured relative transform and lens parameters for your device and recording mode.

This workflow accepts one unprojected video with unrotated frames. Videos already stitched into a panorama and files with rectangular lens views require a different source layout.

## Insta360 360 recordings split across two files

For compatible ONE X2 and X3 recordings with an original version 3 trailer, keep the matching `VID_…_00_….insv` and `VID_…_10_….insv` files in the same folder and open either file in Capture. Selecting both opens one clip. Capture checks both streams and opens compatible pairs as one recording. The native source images for each lens come from its own file.

The 360 preview uses the embedded lens profile on compatible split ONE X2 and X3 recordings. It uses the nominal preview when the profile, decoded crop, or lens orientation falls outside the supported layouts.

Start SLAM with automatic calibration for split INSV recordings. Explicit rig calibration JSON and automatic rig sidecars are unsupported for split INSV because the two streams belong to separate files. If Capture reports an incompatible pair, check that both files came from the same recording and reopen the source.

## Stitched equirectangular video

Open a single unrotated 2:1 video tagged as a monoscopic equirectangular panorama. Capture keeps the panoramic image for timeline review, range selection, and mask editing. Start SLAM uses the projection declared by the video. A separate lens calibration is unnecessary.

Tracking uses six perspective views of the panorama from the same camera center. Capture projects the masks into those views and exports the tracked keyframes and masks as a perspective COLMAP dataset for training. The exported views use a quarter of the source panorama’s width per side. Capture decodes the retained keyframes at full source resolution and projects their masks onto the same pixel grid. For an untagged, unrotated 2:1 monoscopic panorama, choose **Equirectangular** under **Source → Lens layout**. Ordinary untagged videos keep their default projection until you make that choice.

Capture tracks one panorama at a time. Use Range to choose the eligible source frames and SLAM FPS to limit tracking cadence. Capture reads panorama presentation timestamps when opening the source so variable-rate frames, range selection, and per-frame masks use the same timeline. Indexing scans the compressed stream without decoding images. Start SLAM reuses that timeline for the open source and requires reopening Capture if the file changed. In realtime mode, decoding starts at the beginning of the recording to preserve the decoder timeline and may take longer when the range starts late. Capture writes the native views for the finished keyframes when tracking completes.
