# Native Video SLAM

LichtFeld Studio includes a 100% native real-time visual-inertial SLAM and live
dense surface reconstruction subsystem (`lfs_slam`) supporting monocular
perspective videos (calibrated or auto-calibrated), monocular fisheye videos
(including DJI embedded optical calibration and attitude), and dual-fisheye
360 rigs (including Insta360 `.insv` recordings with sidecar `.rig.json`
calibration and raw gyroscope fusion).

## Architecture

- **Hardware video decode (`video.{hpp,cpp}`):** NVDEC hardware decoding with
  CUDA color conversion and CPU fallback.
- **GPU RootSIFT frontend (`tensor_sift.{hpp,cpp}`, `sift_matcher.{hpp,cpp}`, `external/popsift`):**
  PopSIFT GPU feature extraction directly on source images (no full-frame
  undistortion before feature detection) paired with Tensor-Core CUDA batched
  RootSIFT matching.
- **Native visual-inertial SLAM engine (`engine/*`, `tracker.{hpp,cpp}`, `rig_session.{hpp,cpp}`):**
  Clean-room LichtFeld-authored monocular and calibrated multi-lens rig SLAM
  engine featuring unified exact fisheye/rig camera Jacobians, 5-point Essential
  and Homography initialization, Lambda-Twist P3P RANSAC, vocabulary-free
  multi-bucket SimHash-VLAD place recognition, asynchronous local mapping,
  native Eigen Schur-Complement Levenberg-Marquardt local/global bundle
  adjustment, Sim(3) essential-graph loop closure, and IMU/attitude rotation
  fusion.
- **Gravity leveling (`gravity.{hpp,cpp}`):** Optional IMU/accelerometer-assisted
  world-frame leveling so reconstructed maps and exported datasets stand upright.
- **LiDAR-Inertial-Visual MCAP SLAM (`mcap_reader.{hpp,cpp}`, `tersus_mvp_s1.{hpp,cpp}`, `lidar/*`, `lidar_inertial_slam.{hpp,cpp}`):**
  Direct ingestion of Tersus MVP-S1 capture directories and ROS 1 MCAP v0 files
  (uncompressed and zstd chunks) with factory LiDAR-IMU-fisheye calibration,
  synchronized IMU/LiDAR deskewing, 18-DOF IESKF point-to-plane surfel odometry,
  revisiting submap ICP loop closure, 6-DOF pose graph optimization, camera-to-LiDAR
  time-offset calibration, LiDAR-anchored `OPENCV_FISHEYE` visual BA, and metric
  colorized LiDAR cloud + COLMAP dataset export.
- **Live dense surface reconstruction (`depth.{hpp,cpp}`, `cuda/depth_fusion.cu`,
  `cuda/learned_depth_refine.cu`, `src/core/nn/models/moge.{hpp,cpp}`):**
  Native CUDA MoGe-3 depth and normal inference running asynchronously on a
  low-priority CUDA stream, anchored to sparse SLAM landmarks with held-out
  validation, native Eigen Huber/Cauchy scale-graph optimization, multi-view
  consistency fusion, surface consolidation, and zero-copy GPU scene publication.
- **Live viewer & 3DGS handoff (`py_slam_scene.cpp`, `slam_scene_publisher.{hpp,cpp}`,
  `slam_viewport_overlay.{hpp,cpp}`, `slam_live_visuals_cuda.{hpp,cu}`, `slam_panel.py`,
  `preview.{hpp,cpp}`, `colmap_export.{hpp,cpp}`):** Non-blocking bottom-docked
  live HUD with side-by-side feature matching (`Reference Keyframe | Live Frame`),
  optional toggleable live 3D visuals (scan wavefront, trajectory, camera frustum,
  scan beam, sparse landmarks, sighting rays, loop rings, sparse gap-fill, color modes,
  cutaway, and chase/bird's-eye camera views), and binary COLMAP +
  normal-aligned `points3D.ply` export (`--colmap-output` / **Reconstruct 3DGS**)
  for thin normal-aligned 3D Gaussian Splatting with skybox support.

## CLI Usage

Build `lfs_slam_cli` and run on any video or image directory:

```bash
cmake --build build --target lfs_slam_cli
build/src/slam/lfs_slam_cli VIDEO_OR_IMAGE_DIR --colmap-output OUTPUT_DATASET_DIR
```

Inspect embedded camera metadata and lens profiles:

```bash
build/src/slam/lfs_slam_cli --inspect-recording VIDEO [auto|dji|insta360]
```

## Calibration & Coordinates

- Single-lens recordings with embedded DJI calibration, an explicit calibration
  JSON, or generic perspective auto-calibration run directly through the
  monocular tracker.
- Dual-lens `.insv` recordings load embedded per-lens profiles and pair them
  with an explicit rig calibration JSON (or matching `<video>.rig.json` sidecar)
  supplying the fixed lens-to-body transforms.
- Optical camera coordinates follow +X right, +Y down, +Z forward. COLMAP
  exports apply the active gravity alignment so exported cameras, sparse/dense
  points, surface normals, and rectified rig images share one leveled world frame.

## Provenance

- [SIFT provenance](SIFT_PROVENANCE.md)
- [PopSIFT](../../external/popsift/PROVENANCE.md)
- [MoGe-3](../../external/moge/UPSTREAM.json)
