# escape=`

# Toolchain image for building LichtFeld Studio for Windows: Visual Studio 2022
# Build Tools (MSVC), CUDA 12.8, CMake, Ninja, MinGit and vcpkg. The source is
# not part of the image; docker/windows/build.ps1 mounts it and runs the build.

ARG BASE_IMAGE=mcr.microsoft.com/windows/servercore:ltsc2022
FROM ${BASE_IMAGE}

SHELL ["powershell", "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", "$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue';"]

# MSVC, vcpkg and nvcc write paths longer than MAX_PATH.
RUN Set-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -Value 1 -Type DWord

# Visual Studio 2022 Build Tools, the compiler generation CUDA 12.8 supports.
# VC.Redist provides the MSVC runtime DLLs the portable package ships; the
# libplacebo port (.github/overlays/libplacebo) compiles with VC.Llvm.Clang's clang-cl.
ARG VS_BUILDTOOLS_URL=https://aka.ms/vs/17/release/vs_buildtools.exe
ARG VS_COMPONENTS="Microsoft.VisualStudio.Workload.VCTools Microsoft.VisualStudio.Component.VC.Tools.x86.x64 Microsoft.VisualStudio.Component.VC.Redist.14.Latest Microsoft.VisualStudio.Component.Windows11SDK.22621 Microsoft.VisualStudio.Component.VC.Llvm.Clang"
RUN curl.exe -fsSL --retry 5 -o C:\vs_buildtools.exe $env:VS_BUILDTOOLS_URL; `
    if ($LASTEXITCODE -ne 0) { throw 'Visual Studio Build Tools download failed' }; `
    $sig = Get-AuthenticodeSignature -LiteralPath C:\vs_buildtools.exe; `
    if ($sig.Status -ne 'Valid' -or -not $sig.SignerCertificate -or $sig.SignerCertificate.Subject -notlike '*CN=Microsoft Corporation*') { throw ('Visual Studio Build Tools signature check failed: ' + $sig.Status) }; `
    $installArgs = @('--quiet', '--wait', '--norestart', '--nocache', '--installPath', 'C:\BuildTools'); `
    foreach ($component in ($env:VS_COMPONENTS -split '\s+')) { if ($component) { $installArgs += @('--add', $component) } }; `
    $process = Start-Process -FilePath C:\vs_buildtools.exe -ArgumentList $installArgs -Wait -PassThru; `
    if ($process.ExitCode -notin 0, 3010) { throw ('Visual Studio Build Tools install failed with exit code {0}' -f $process.ExitCode) }; `
    Remove-Item C:\vs_buildtools.exe -Force; `
    if (-not (Test-Path C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat)) { throw 'vcvars64.bat is missing after the install' }

# CUDA comes from NVIDIA's redistributable archives: only the components the
# build uses, about 180 MB instead of the 3 GB desktop installer.
ARG CUDA_VERSION=12.8.0
ARG CUDA_COMPONENTS="cuda_nvcc cuda_cudart cuda_cccl cuda_nvtx cuda_nvml_dev cuda_profiler_api libcurand libnvjpeg"
COPY install-cuda.ps1 C:/setup/install-cuda.ps1
RUN C:\setup\install-cuda.ps1 -Version $env:CUDA_VERSION -Destination C:\CUDA -Components $env:CUDA_COMPONENTS

ARG MINGIT_VERSION=2.47.1
ARG MINGIT_SHA256=50b04b55425b5c465d076cdb184f63a0cd0f86f6ec8bb4d5860114a713d2c29a
RUN $url = 'https://github.com/git-for-windows/git/releases/download/v{0}.windows.1/MinGit-{0}-64-bit.zip' -f $env:MINGIT_VERSION; `
    curl.exe -fsSL --retry 5 -o C:\mingit.zip $url; `
    if ($LASTEXITCODE -ne 0) { throw ('MinGit download failed: ' + $url) }; `
    $hash = (Get-FileHash -LiteralPath C:\mingit.zip -Algorithm SHA256).Hash; `
    if ($hash -ne $env:MINGIT_SHA256.ToUpperInvariant()) { throw ('MinGit SHA-256 mismatch: ' + $hash) }; `
    New-Item -ItemType Directory -Force C:\Git | Out-Null; `
    tar.exe -xf C:\mingit.zip -C C:\Git; `
    if ($LASTEXITCODE -ne 0) { throw 'MinGit extraction failed' }; `
    Remove-Item C:\mingit.zip -Force; `
    & C:\Git\cmd\git.exe config --system core.longpaths true; `
    & C:\Git\cmd\git.exe config --system --add safe.directory '*'

# Windows tar cannot create a folder in the drive root that the archive does not
# list on its own, so the zip is unpacked into an existing folder first.
ARG CMAKE_VERSION=4.0.3
ARG CMAKE_SHA256=b59a31dfbfa376a4aaea9ff560ff2b29f78ee5f9fb15447fc71ae7bf9fea9379
RUN $name = 'cmake-{0}-windows-x86_64' -f $env:CMAKE_VERSION; `
    $url = 'https://github.com/Kitware/CMake/releases/download/v{0}/{1}.zip' -f $env:CMAKE_VERSION, $name; `
    curl.exe -fsSL --retry 5 -o C:\cmake.zip $url; `
    if ($LASTEXITCODE -ne 0) { throw ('CMake download failed: ' + $url) }; `
    $hash = (Get-FileHash -LiteralPath C:\cmake.zip -Algorithm SHA256).Hash; `
    if ($hash -ne $env:CMAKE_SHA256.ToUpperInvariant()) { throw ('CMake SHA-256 mismatch: ' + $hash) }; `
    New-Item -ItemType Directory -Force C:\cmake-unpack | Out-Null; `
    tar.exe -xf C:\cmake.zip -C C:\cmake-unpack; `
    if ($LASTEXITCODE -ne 0) { throw 'CMake extraction failed' }; `
    Move-Item -LiteralPath (Join-Path 'C:\cmake-unpack' $name) -Destination C:\CMake; `
    Remove-Item C:\cmake.zip, C:\cmake-unpack -Recurse -Force; `
    & C:\CMake\bin\cmake.exe --version; `
    if ($LASTEXITCODE -ne 0) { throw 'cmake --version failed' }

ARG NINJA_VERSION=1.12.1
ARG NINJA_SHA256=f550fec705b6d6ff58f2db3c374c2277a37691678d6aba463adcbb129108467a
RUN $url = 'https://github.com/ninja-build/ninja/releases/download/v{0}/ninja-win.zip' -f $env:NINJA_VERSION; `
    curl.exe -fsSL --retry 5 -o C:\ninja.zip $url; `
    if ($LASTEXITCODE -ne 0) { throw ('Ninja download failed: ' + $url) }; `
    $hash = (Get-FileHash -LiteralPath C:\ninja.zip -Algorithm SHA256).Hash; `
    if ($hash -ne $env:NINJA_SHA256.ToUpperInvariant()) { throw ('Ninja SHA-256 mismatch: ' + $hash) }; `
    New-Item -ItemType Directory -Force C:\Ninja | Out-Null; `
    tar.exe -xf C:\ninja.zip -C C:\Ninja; `
    if ($LASTEXITCODE -ne 0) { throw 'Ninja extraction failed' }; `
    Remove-Item C:\ninja.zip -Force

RUN $path = 'C:\CMake\bin;C:\Ninja;C:\Git\cmd;C:\CUDA\bin;' + [Environment]::GetEnvironmentVariable('Path', 'Machine'); `
    [Environment]::SetEnvironmentVariable('Path', $path, 'Machine')

ENV CUDA_PATH=C:\CUDA `
    CUDA_PATH_V12_8=C:\CUDA `
    CUDACXX=C:\CUDA\bin\nvcc.exe `
    VCPKG_ROOT=C:\vcpkg `
    VCPKG_DISABLE_METRICS=1

# A full clone: vcpkg resolves the manifest's builtin-baseline and version pins
# from the repository history. container-build.ps1 fetches newer baselines.
RUN & C:\Git\cmd\git.exe clone --quiet https://github.com/microsoft/vcpkg.git C:\vcpkg; `
    if ($LASTEXITCODE -ne 0) { throw 'vcpkg clone failed' }; `
    & C:\vcpkg\bootstrap-vcpkg.bat -disableMetrics; `
    if ($LASTEXITCODE -ne 0) { throw 'vcpkg bootstrap failed' }

WORKDIR C:\

# The container idles between builds; build.ps1 runs each build with docker exec.
CMD ["powershell", "-NoLogo", "-NoProfile", "-Command", "while ($true) { Start-Sleep -Seconds 3600 }"]
