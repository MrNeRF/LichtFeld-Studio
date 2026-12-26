---
title: Getting Started
description: Install or build LichtFeld Studio v0.5.5, check system requirements, and run your first verified inspection and headless 3D Gaussian Splatting training workflow.
section: "getting-started"
order: 1
version: "0.5.5"
badge: "Start Here"
summary: System requirements, release installs, source builds, and a 5-minute executable quickstart.
---

# Getting Started with LichtFeld Studio 0.5.5

**LichtFeld Studio** is a high-performance C++/CUDA application for end-to-end 3D and 4D Gaussian Splatting (3DGS / 4DGS). It combines native GPU SLAM capture, LibTorch-free CUDA training, interactive Vulkan viewport editing, OpenXR VR viewing, Python/RmlUI extensibility, and an embedded Model Context Protocol (MCP) server inside a single desktop and CLI binary.

## What Is Included in v0.5.5

![LichtFeld Studio 0.5.5 workspace showing the top toolbar, left tool rail, right Scene and Rendering docks, and an interactive 3D crop box](../assets/editor-workspace.webp)

- **Capture & GPU SLAM**: Reconstruct camera trajectories and dense metric geometry directly from raw video (`.mp4`, `.mov`, `.m4v`, `.qt`), 360° equirectangular or packed dual-fisheye footage (`.insv`, `.osv`), rigid multi-camera rigs, and VI-MCAP / LiDAR captures such as the Tersus MVP-S1. See [Capture & GPU SLAM](/docs/workflows/capture-and-slam/).
- **LibTorch-Free CUDA Training**: Train with **MRNF** (default), **MCMC**, or **IGS+**, using either the **SfM** or **LiDAR** training profile, optional 3DGUT lens distortion, learned skyspheres, DA3 depth/normal supervision, ROI crop boxes, and POPSpa sparsification. See [Training & Optimization](/docs/workflows/training-and-optimization/).
- **Temporal 4DGS**: Train synchronized multiview sequences (`--temporal`), play back `.asog`, `.trigsbin`, temporal `.ply`, and numbered PLY sequences, and sample animated splats into frame sequences. See [Temporal 4DGS](/docs/workflows/temporal-4dgs/).
- **Portable `.licht` Projects & Multi-Format I/O**: Save your full session—trained checkpoints, scene graph, selections, layout, sequencer timeline, and Slang user shaders—in one crash-safe `.licht` file, and convert cleanly across `.ply`, `.spz` (v3/v4), `.sog`/`.ssog`, `.rad`, `.usd`/`.usdz`, `.glb`, `.html`, `.schem`, and `.voxel.*`. See [Projects & Formats](/docs/getting-started/projects-and-formats/).
- **Editor, Viewport, VR & Scripting**: Paint selections with a symlog depth box, align and scale scenes with measured distances or AprilTags, author live Slang splat shaders, view scenes in OpenXR VR with hand tracking, automate workflows via [Python Scripting](/docs/python/scripting-and-tensors/) or [MCP (167 tools)](/docs/reference/mcp/), and extend the UI with [Plugins](/docs/guide/).

## System Requirements

### Runtime Requirements (Prebuilt Releases)

| Component | Requirement |
| --- | --- |
| **GPU** | NVIDIA GPU with CUDA Compute Capability **SM 7.5+** (Turing / RTX 20-series, Ampere / RTX 30-series, Ada / RTX 40-series, or newer) |
| **Graphics & Compute** | Up-to-date NVIDIA driver supporting Vulkan and CUDA 12.8+ |
| **Operating System** | 64-bit **Linux** (X11 or Wayland display server for GUI; headless CLI works without a display) or **Windows 10/11 x64** |
| **Memory** | 16 GB+ system RAM recommended; 8 GB+ VRAM for typical scenes (16–24 GB VRAM recommended for high-resolution or 4DGS captures) |

> **Note:** Portable release packages bundle CUDA runtime libraries, Python 3.12 stdlib, shaders, icons, and fonts. End users running a portable release do **not** need the CUDA Toolkit or vcpkg installed—only a compatible NVIDIA driver.

### Build-from-Source Requirements

Building LichtFeld Studio from source requires:

- **CUDA Toolkit 12.8+**
- **CMake 3.30+**
- **vcpkg** with the `VCPKG_ROOT` environment variable set
- **Linux**: **GCC 14+** (`gcc-14`, `g++-14`) and X11/Wayland + GTK3 development libraries
- **Windows**: **Visual Studio 2022 v17.10+** with the **Desktop development with C++** workload and the **C++ Clang Compiler for Windows** individual component (`clang-cl` is used to build `libplacebo` with a Microsoft-compatible ABI; MSBuild LLVM toolset support is optional)

## Installing a Release

Download the `v0.5.5` portable archive for Linux or Windows from the [GitHub Releases](https://github.com/MrNeRF/LichtFeld-Studio/releases/tag/v0.5.5) page and unpack it into a dedicated folder:

- **Linux portable layout**: Launch via `./dist/bin/run_lichtfeld.sh` so the bundled CUDA and runtime libraries under `dist/lib/` resolve automatically.
- **Windows portable layout**: Keep `LichtFeld-Studio.exe`, `bin/` (including `bin/bin.manifest`), `Lib/`, and `share/LichtFeld-Studio/` together in the same folder, and launch `LichtFeld-Studio.exe` from the package root.

To verify a release install from the terminal:

```bash check="cli" title="Verify installed binary and print CLI help"
LichtFeld-Studio --version
LichtFeld-Studio --help
```

## Building from Source

### Linux Prerequisites (Debian / Ubuntu)

On Linux, SDL3 requires at least one windowing backend (X11 or Wayland) and `nativefiledialog-extended` builds against GTK 3 (`libgtk-3-dev`). Install the prerequisite packages before configuring:

```bash check="none" reason="Debian/Ubuntu apt package installation commands" title="Install Linux build dependencies"
sudo apt install \
  git curl unzip cmake gcc-14 g++-14 ccache ninja-build zip tar pkg-config python3 python3-dev \
  libxinerama-dev libxcursor-dev xorg-dev libglu1-mesa-dev \
  libwayland-dev libxkbcommon-dev libegl-dev libdecor-0-dev libibus-1.0-dev libdbus-1-dev \
  libsystemd-dev libgtk-3-dev nasm autoconf autoconf-archive automake libtool
```

If you intentionally want a headless-only build on a machine without X11 or Wayland headers, pass `-DLFS_ENFORCE_LINUX_GUI_BACKENDS=OFF` to CMake.

### Native Development Build

A native build compiles CUDA kernels specifically for your local GPU architecture for the fastest incremental build times:

```bash check="none" reason="Git clone and CMake native build commands" title="Configure and compile a native build"
git clone --branch v0.5.5 https://github.com/MrNeRF/LichtFeld-Studio.git
cd LichtFeld-Studio
cmake -B build
cmake --build build -j 16
```

To build only Release vcpkg dependencies (saving disk space and build time on x64), use the Release-only presets:

| Platform | Release Preset | RelWithDebInfo Preset |
| --- | --- | --- |
| Linux x64 | `linux-release` | `linux-relwithdebinfo` |
| Windows x64 | `windows-release` | `windows-relwithdebinfo` |

```bash check="none" reason="CMake preset build commands" title="Build with Release-only dependency preset"
cmake --preset linux-release
cmake --build --preset linux-release
```

### Portable Distribution Build

To assemble a self-contained distribution package that targets GPUs from `BUILD_CUDA_MIN_SM` (default `75` = Turing, `80` = Ampere, `89` = Ada) upward with PTX forward compatibility:

```bash check="none" reason="CMake portable distribution build and install commands" title="Build a portable distribution package"
cmake -B build -DBUILD_PORTABLE=ON
cmake --build build -j 16
cmake --install build --prefix ./dist
```

### Model Weight Cache & Offline Preloading

Features such as DA3 depth/normal preprocessing, SLAM tracking, SAM 2.1 masking, LLMDet semantic selection, and LPIPS evaluation automatically download SHA-256-verified native `.lfw` weights on first use into `~/.lichtfeld/onnx/` (Linux) or `%USERPROFILE%\.lichtfeld\onnx\` (Windows). For air-gapped or CI machines, preload and verify weights explicitly or block downloads:

```bash check="cli" title="Preload and verify DA3 and SAM 2.1 weights"
LichtFeld-Studio preprocess --download-only
LichtFeld-Studio mask-video --download-only
```

Use `--no-download` on `preprocess`, `mask-video`, `compare`, or training runs to require already verified local weights.

## 5-Minute Executable Quickstart

Every workflow script in this documentation runs directly against the `LichtFeld-Studio` binary and the tiny fixtures shipped under `docs/snippets/fixtures/`.

### 1. Inspect Your Binary, Capabilities, and a `.licht` Project

```bash snippet="cli/getting-started-inspect.sh" region="quickstart" exec="cli" title="Inspect version, converter capabilities, and project checkpoints" run="bash docs/snippets/cli/getting-started-inspect.sh"
```

### 2. Run a Fast Headless Training Smoke Pass

Train a 5-iteration MRNF model on `mini-dataset/`, writing both a resumable `project.licht` and an exported `splat_5.ply`:

```bash snippet="cli/training-smoke.sh" region="train" exec="cli-smoke-gpu" title="Run a 5-iteration headless MRNF training pass" run="bash docs/snippets/cli/training-smoke.sh"
```

### 3. Open the Output in the Interactive Viewer

Pass a `.licht` project, splat file, or mesh to `-v` to launch the desktop viewport:

```bash check="cli" title="Open a trained project or splat in the GUI"
LichtFeld-Studio -v ./output/project.licht
```

> **Tip:** In `v0.5.5`, `-v` / `--view` accepts a single file path or a directory path (to load all supported files in that directory). For headless dataset training from an untrained project or dataset directory, pass `-d <path> -o <output> --headless`.

## How Executable & Verified Docs Work

The `v0.5.5` documentation is authored inside the LichtFeld Studio repository alongside pinned `v0.5.5` (`b496983141`) CLI, MCP, configuration, and Python stub manifests. Verification runs in two tiers:

- **Tier 1 (CPU-only static verification)**: Parses every doc page and backed snippet, enforces zero unlabeled executable code fences, validates every `LichtFeld-Studio` CLI invocation against `cli-manifest.json`, validates every MCP call against `mcp-manifest.json`, checks all JSON/TOML configs against `config-schemas.json`, typechecks Python snippets with `pyright` against `v0.5.5` stubs, and verifies internal links and anchors.
- **Tier 2 (Live GPU/CLI/Plugin execution)**: Runs every backed shell script, Python script, headless script, optimization config, batch dry-run, and sample plugin against a real `LichtFeld-Studio` build in isolated `HOME`, `TMPDIR`, and `LFS_ASSET_MANAGER_DIR` directories so user state under `~/.lichtfeld` is never touched.

Run the verification suites locally:

```bash check="none" reason="Docs verification test runner commands" title="Run Tier 1 (web repo) and Tier 2 (LichtFeld-Studio pytest) verification"
# In lichtfeld-studio-web (Tier 1 static verification)
pnpm docs:verify

# In LichtFeld-Studio (Tier 2 native pytest suite, CPU + GPU)
pytest tests/python/test_docs_snippets.py -v
```

## Next Steps

- Learn the `.licht` container and every supported import/export format in [Projects & Formats](/docs/getting-started/projects-and-formats/).
- Reconstruct poses and dense surfaces from video or LiDAR in [Capture & GPU SLAM](/docs/workflows/capture-and-slam/).
- Tune MRNF, MCMC, IGS+, LiDAR priors, optics, and ROI training in [Training & Optimization](/docs/workflows/training-and-optimization/).
- Explore the complete [CLI Reference](/docs/reference/cli/), [MCP Reference](/docs/reference/mcp/), [Python Scripting](/docs/python/scripting-and-tensors/), and [Plugin Developer Guide](/docs/guide/).
