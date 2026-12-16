# Windows build in a Docker container

Builds the Windows version of LichtFeld Studio in a Windows container, with
nothing installed on the host apart from Docker Desktop. The result is a
portable package (the nightly layout) that runs on the host or any other
Windows PC with an NVIDIA driver 570 or newer. No GPU is needed to build.

The image holds Visual Studio 2022 Build Tools, CUDA 12.8, CMake, Ninja, MinGit
and vcpkg. `build.ps1` builds the image on first use, compiles the repository in
a container that keeps its build tree, and copies the package out.

## One-time Docker Desktop setup

1. Switch Docker Desktop to Windows containers: tray icon > **Switch to Windows
   containers...** (Windows 10/11 Pro or Enterprise). Docker may enable the
   Hyper-V and Containers features and ask for a restart.
2. Give Windows containers room. In **Settings > Docker Engine** (while in
   Windows containers mode), add these keys to the JSON and click
   **Apply & restart**:

   ```json
   "data-root": "F:\\docker-windows",
   "storage-opts": ["size=120GB"]
   ```

   `data-root` moves Windows images and containers to a drive with about
   100 GB free (by default they go to `C:\ProgramData\Docker`). `storage-opts`
   raises the 20 GB disk each image build step gets by default (`build.ps1`
   further sizes the persistent build container itself to 200 GB).

## Build

From PowerShell in the repository:

```powershell
.\docker\windows\build.ps1
```

From WSL:

```sh
powershell.exe -ExecutionPolicy Bypass -File "$(wslpath -w docker/windows/build.ps1)"
```

The package lands in `build-windows-docker\Release\LichtFeld-Studio.exe`.

The first run is slow: it builds the image, then vcpkg compiles every
dependency before the application itself. Later runs reuse the container's
build tree and recompile only what changed.

| Option | Effect |
| --- | --- |
| `-Configuration RelWithDebInfo` | Release build with debug symbols |
| `-Jobs 16` | Parallel compile jobs (default 12; nvcc needs a few GB per job) |
| `-Memory 64g -CpuCount 32` | Container size; applies when the container is created |
| `-CudaMinSm 86` | Lowest GPU architecture for the PTX build (default: project default) |
| `-OutputDir D:\out` | Where the package is copied |
| `-Clean` | Delete the build tree first |
| `-NewContainer` | Replace the container; keeps the image and the vcpkg package cache |
| `-RebuildImage` | Rebuild the image, e.g. after editing the Dockerfile |

## What is kept where

| Name | Kind | Contents |
| --- | --- | --- |
| `lichtfeld-win-build:latest` | image | Toolchain |
| `lichtfeld-win-build` | container | Source copy, build tree, vcpkg clone and downloads |
| `lichtfeld-win-vcpkg-cache` | volume | Built vcpkg packages |

To remove everything: `docker rm -f lichtfeld-win-build`,
`docker volume rm lichtfeld-win-vcpkg-cache`, `docker rmi lichtfeld-win-build`.
