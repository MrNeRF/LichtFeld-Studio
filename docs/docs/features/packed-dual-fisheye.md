# Packed dual-fisheye video in Capture

Open the original video in Capture. For a single video track containing two square lens views, **Source → Lens layout** offers the layout that matches the coded frame dimensions. Capture expands the options when the initial preview looks like two fisheye views. Select **Side by side** or **Top / bottom** to confirm the layout and see both lenses in the timeline and previews. Use **Swap lenses** if the displayed order differs from the order in your calibration. Changing the layout or order resets source edits and detaches the existing calibration.

Range, Mask and frame export use the two separate lens views. You can inspect and export the frames before attaching calibration. **Start SLAM** estimates the rig calibration if no calibration file is supplied. The estimate needs a moving camera and sufficient visual features. Use a measured rig calibration if the estimate fails or you need known rig geometry.

Choose a `lichtfeld-rig-v1` JSON with two `cameras` entries in the order shown in Capture. Both entries use the same physical `stream_index`. Include `profile_id`, `sensor_from_rig_rotation`, `sensor_from_rig_translation`, and an inline `lens_calibration` for each entry. The lens dimensions and camera matrix describe each cropped view in coded pixel coordinates. Supported inline models are `ThetaPolynomial4`, `ThetaPolynomial5Tangential`, and `Insta360Unified`. Use the measured relative transform and lens parameters for your device and recording mode.

This workflow accepts one unprojected video with unrotated frames. Videos already stitched into a panorama and files with rectangular lens views require a different source layout.
