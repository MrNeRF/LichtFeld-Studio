# Building and Distribution

## Requirements

- CUDA Toolkit 12.8+
- CMake 3.30+
- vcpkg (`VCPKG_ROOT` environment variable set)
- GCC 14+ (Linux) or Visual Studio 2022 v17.10+ (Windows)

Windows builds require the **C++ Clang Compiler for Windows** Visual Studio
Installer individual component in addition to the regular C++ desktop workload.
It provides `clang-cl`, which is used only to build libplacebo (an unconditional
dependency of the standard build) with a Microsoft-compatible ABI. The port
locates `clang-cl.exe` on `PATH` or under `VSINSTALLDIR`/`VCINSTALLDIR` (for
example from the x64 Native Tools Command Prompt). **MSBuild support for LLVM
(clang-cl) toolset** is optional and only needed if you want the LLVM toolset
selectable in Visual Studio IDE projects; the vcpkg port itself does not use
MSBuild. The rest of LichtFeld Studio continues to use the configured Visual
Studio/MSVC toolchain.

## Contributor Setup

Install the repository's pre-commit hook after cloning:

```bash
cp tools/pre-commit .git/hooks/pre-commit
chmod +x .git/hooks/pre-commit
```

The hook applies `clang-format` to staged C, C++, and CUDA source files outside
`external/` before each commit.

## Linux Prerequisites

On Linux, LichtFeld Studio requires SDL3 to be built with at least one windowing backend (`x11` or `wayland`).
SDL3's vcpkg port can otherwise build "successfully" and produce a binary that fails at startup with `No available video device`.

Debian/Ubuntu packages used by CI:

```bash
sudo apt install \
  git curl unzip cmake gcc-14 g++-14 ccache ninja-build zip tar pkg-config python3 python3-dev \
  libxinerama-dev libxcursor-dev xorg-dev libglu1-mesa-dev \
  libwayland-dev libxkbcommon-dev libegl-dev libdecor-0-dev libibus-1.0-dev libdbus-1-dev \
  libsystemd-dev libgtk-3-dev nasm autoconf autoconf-archive automake libtool
```

`libgtk-3-dev` is required because `nativefiledialog-extended` is built from source on Linux
against its GTK backend rather than taken from vcpkg; see `cmake/SetupNativeFileDialog.cmake`.
Without it configure fails with `pkg-config could not locate `gtk+-3.0``.

The configure step now fails early if neither a usable X11 stack nor a usable Wayland stack is present.
If you intentionally want a headless or experimental build, pass `-DLFS_ENFORCE_LINUX_GUI_BACKENDS=OFF`.

## Build Options

### 1. Native Build (Development)

Builds for your GPU only. Fastest compile time.

```bash
cmake -B build
cmake --build build -j 16
./build/LichtFeld-Studio --help

# Example training run (writes /path/to/output/project.licht; add --headless and --export ply for a CLI-only splat export)
./build/LichtFeld-Studio -d /path/to/data -o /path/to/output
```

#### Release-only dependencies (optional)

Native x64 Windows and Linux builds can use these presets to build only the
Release variants of vcpkg dependencies, including host tools:

| Platform | Release application | Optimized application with debug information |
| --- | --- | --- |
| Windows x64 | `windows-release` | `windows-relwithdebinfo` |
| Linux x64 | `linux-release` | `linux-relwithdebinfo` |

For example, from an initialized Windows x64 MSVC/CUDA development shell:

```sh
cmake --preset windows-release
cmake --build --preset windows-release
```

Each preset uses its own build directory. Release and RelWithDebInfo on the
same platform share the dependency recipe and can reuse compatible binary
cache entries; the first Release-only install may rebuild packages. The
standard `build` and `debug` presets remain available, with tests opt-in.

See the [developer build guide](docs/development/build.md#release-only-dependency-profiles)
for all commands, cache behavior and dependency-symbol coverage. To keep an
existing `cmake --build build ...` command, follow the
[existing Ninja directory migration](docs/development/build.md#keeping-an-existing-ninja-build-directory),
including `-B build` and `-DBUILD_TESTS=ON` when building `lichtfeld_tests`.
The [test prerequisites](#tests) still apply.

### 2. Portable Build (Distribution)

Creates a self-contained package that works on any machine with an NVIDIA driver.

```bash
cmake -B build -DBUILD_PORTABLE=ON
cmake --build build -j 16
cmake --install build --prefix ./dist

./dist/bin/run_lichtfeld.sh --help

# Example training run (writes /path/to/output/project.licht)
./dist/bin/run_lichtfeld.sh -d /path/to/data -o /path/to/output
```

## Tests

The tensor comparison tests validate the built-in tensor library against LibTorch as an
oracle, so a LibTorch SDK is required to configure the test build. It is not needed for the
application itself, which is LibTorch-free.

Download the LibTorch C++ SDK matching your CUDA version from
[pytorch.org](https://pytorch.org/get-started/locally/) (select **LibTorch** as the package
and **C++/Java** as the language) and unpack it so `TorchConfig.cmake` resolves:

| Platform | Expected location |
|---|---|
| Linux | `external/libtorch/` |
| Windows (Release) | `external/release/libtorch/` |
| Windows (Debug) | `external/debug/libtorch/` |

```bash
# Linux, from the repository root
curl -L -o libtorch.zip "<libtorch-download-url>"
unzip -q libtorch.zip -d external/
```

Configuring without it fails at `find_package(Torch REQUIRED)`. Some LibTorch builds link
CUDA libraries they do not ship; if the test binaries then fail to start with a missing
shared library, install the named library or use a build that bundles its CUDA dependencies.

Tests are a separate opt-in build:

```bash
cmake -S . -B build/tests -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTS=ON
cmake --build build/tests \
  --target lichtfeld_tests tensor_hardening_tests \
  -j6
```

Run the CTest label that matches the subsystem and cost of the change:

| Label | Use it for |
|---|---|
| `fast` | Default developer loop: core unit tests, fast Python tests, focused GPU contracts, and some real-data loader checks |
| `slow` | Dataset loaders, training, interop, and other multi-second integration paths |
| `nightly` | Stress, large-tensor, real-data, and optional-codec coverage |
| `hardening` | Isolated tensor hardening and crash-prone oracle tests |
| `discovery` | Discovery fuzzing and parameter sweeps |
| `gpu` | All registered tests that require GPU execution |

For example:

```bash
ctest --test-dir build/tests --output-on-failure -L fast
ctest --test-dir build/tests --output-on-failure -L slow
ctest --test-dir build/tests --output-on-failure -L nightly
```

### Localization contracts

The localization contracts are a small, headless validation suite. They validate
locale key and placeholder parity, one-key-per-line JSON formatting, literal
translation-key references, RML directives, count-sensitive plural-form rules,
the hardcoded-UI-text audit, and localized cached UI state. They do not build
or execute the GUI, LibTorch, or CUDA test targets. The contributor guide
documents the locale conventions and language-specific grammar policy.

Register the contracts in an existing build directory:

```bash
cmake -S . -B build -DBUILD_LOCALIZATION_TESTS=ON
cmake --build build --target test_localization_contracts
```

The custom target runs the single CTest entry named `LocalizationContracts`.
It can also be invoked directly after configuration:

```bash
ctest --test-dir build/tests --output-on-failure -R LocalizationContracts
```

The repository intentionally ignores `data/`, but several fast, slow, nightly,
and GPU tests read real files from `data/bicycle` or `data/garden`. Populate
those paths with compatible real datasets before running the affected tiers.
Synthetic placeholder input is not a substitute: loader, training, image-codec,
and checkpoint tests assert the expected images, masks, COLMAP files, or point
cloud exist on disk.

## What's the Difference?

| | Native Build | Portable Build |
|---|---|---|
| **Output** | `build/LichtFeld-Studio` (66 MB) | `dist/` folder (518 MB) |
| **Target needs CUDA** | Yes | No |
| **Target needs vcpkg** | Yes | No |
| **Self-contained** | No | Yes |
| **Use case** | Development | End-user distribution |

## Distribution Contents

Linux:

```
dist/
├── bin/
│   ├── LichtFeld-Studio
│   ├── lichtfeld-thumbnailer # File manager thumbnails
│   └── run_lichtfeld.sh    # Use this to launch
├── lib/                    # Bundled CUDA & runtime libs
├── share/LichtFeld-Studio/ # Shaders, icons, fonts
├── share/mime/             # .licht file type
├── share/thumbnailers/     # .licht thumbnailer entry
└── LICENSE                 # GPL-3.0
```

Windows portable packages contain `LichtFeld-Studio.exe` at the root, runtime
DLLs and `bin.manifest` in `bin/`, Python's standard library in `Lib/`, and
resources in `share/LichtFeld-Studio/`. Launch the root executable and keep the
whole package together; `bin/bin.manifest` is required to resolve its DLLs.
Use a full `cmake --install` to assemble the distribution. Packaging requires
the Windows SDK `mt.exe` selected by CMake to update the installed executable's
manifest before distribution signing.

### Project thumbnails in Linux file managers

File managers that use freedesktop thumbnailers can show the preview stored in a
`.licht` project. This needs Python 3. A `dist/` folder is not on the desktop's
search path, so copy the three files to `/usr/local` and update the file type
database:

```bash
sudo install -D -m 755 dist/bin/lichtfeld-thumbnailer -t /usr/local/bin
sudo install -D -m 644 dist/share/thumbnailers/lichtfeld-studio.thumbnailer -t /usr/local/share/thumbnailers
sudo install -D -m 644 dist/share/mime/packages/lichtfeld-studio.xml -t /usr/local/share/mime/packages
sudo update-mime-database /usr/local/share/mime
```

A system install, such as `cmake --install build --prefix /usr/local`, already puts
these files in place but does not update the database. Run only the last command
after it, with the `share/mime` folder of your prefix.

Then restart the file manager. Use `/usr/local` rather than `~/.local`, because
GNOME runs thumbnailers in a sandbox that cannot see the home directory.

## CMake Options

| Option | Default | Description |
|--------|---------|-------------|
| `BUILD_PORTABLE` | OFF | Create self-contained distribution |
| `BUILD_CUDA_PTX_ONLY` | OFF | PTX-only build (auto-enabled by PORTABLE) |
| `BUILD_CUDA_MIN_SM` | 75 | Minimum GPU (75=Turing, 80=Ampere, 89=Ada) |
| `BUILD_TESTS` | OFF | Build test suite |
| `BUILD_LOCALIZATION_TESTS` | OFF | Register headless localization contract tests |
| `LFS_ENFORCE_LINUX_GUI_BACKENDS` | ON | Linux only. Fail configure if SDL3 would be built without both X11 and Wayland |
| `LFS_CUDA_COMPILER_CACHE` | *(empty)* | Compiler cache for CUDA only. Empty follows the auto-detected launcher; `OFF` disables CUDA caching; or name/path of a launcher such as `ccache`. Needed where nvcc cannot be wrapped by sccache |

## Preprocess Model Downloads

The `preprocess` subcommand and camera tracking download the default DA3METRIC-LARGE
native `.lfw` weights on first use when `--model` is not provided. The cached
model and every downloaded temporary file are SHA-256 verified on Windows and
Linux before use. A hash mismatch deletes the untrusted temporary file, rejects
the cached model, and exits with an error. Use `preprocess --download-only` to
preload and verify the cache, or `--no-download` to require an already verified
cache entry.

## Troubleshooting

**"CUDA driver version is insufficient"** - Update NVIDIA driver.

**"no kernel image is available"** - GPU is older than `BUILD_CUDA_MIN_SM`. Rebuild with lower value.

**Missing libraries on target** - Use `run_lichtfeld.sh` (Linux). For Windows portable packages, keep `bin/` and `bin/bin.manifest` beside the root executable; DLLs stay inside `bin/`. Regular Windows builds keep their existing DLL layout.

**"SDL3 was found, but the resolved SDL build does not expose an X11 or Wayland video backend"** - A stale vcpkg SDL3 artifact is being reused. Remove SDL3 from the local vcpkg install/build cache, then reconfigure with binary-cache bypass enabled:

```bash
lfs="$(pwd)"
triplet="${VCPKG_TARGET_TRIPLET:-x64-linux}"
cd "$VCPKG_ROOT"
./vcpkg remove "sdl3:$triplet" --recurse \
  --x-install-root="$lfs/build/vcpkg_installed" \
  --x-packages-root="$VCPKG_ROOT/packages" \
  --x-buildtrees-root="$VCPKG_ROOT/buildtrees"

cd "$lfs"
VCPKG_BINARY_SOURCES='clear;default,write' cmake -B build -G Ninja --fresh
cmake --build build -j"$(nproc)"
```
