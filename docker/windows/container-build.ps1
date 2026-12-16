<#
Runs inside the lichtfeld-win-build container; docker/windows/build.ps1 starts it.

Copies the read-only source mount (C:\src) to C:\s, configures the
windows-release or windows-relwithdebinfo preset as a portable build (the
nightly package layout), compiles it, and installs the package to
C:\stage\<Configuration>, from where build.ps1 copies it to the host.

The build tree in C:\b stays in the container, so the next run recompiles only
what changed. The source is copied rather than built in place because the
mounted folder is slow and its resolved paths confuse some tools.
#>
[CmdletBinding()]
param(
    [ValidateSet('Release', 'RelWithDebInfo')]
    [string]$Configuration = 'Release',
    [ValidateRange(1, 256)]
    [int]$Jobs = 12,
    # Lowest GPU architecture for the PTX build (BUILD_CUDA_MIN_SM); empty keeps the project default.
    [ValidatePattern('^$|^[0-9]+$')]
    [string]$CudaMinSm = '',
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$MountedSource = 'C:\src'
$Source = 'C:\s'
$Preset = if ($Configuration -eq 'Release') { 'windows-release' } else { 'windows-relwithdebinfo' }
# Keep "windows" out of the build path: the portable install's dependency scan
# (CMakeLists.txt, BUILD_PORTABLE) drops every resolved DLL whose path matches
# .*[Ww]indows.*, which would leave cudart64_12.dll and curand64_10.dll out.
$BuildDir = "C:\b\$($Configuration.ToLowerInvariant())"
$StageDir = "C:\stage\$Configuration"
$VcpkgRoot = 'C:\vcpkg'

function Write-Step([string]$Message) {
    Write-Host ''
    Write-Host ('[{0:HH:mm:ss}] {1}' -f (Get-Date), $Message)
}

# Runs a native command and stops the build if it fails. Windows PowerShell
# turns stderr output into error records when ErrorActionPreference is Stop, so
# lower the preference while invoking native tools.
function Invoke-Native([string]$FilePath, [string[]]$Arguments) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $FilePath @Arguments | Out-Host
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
    if ($exitCode -ne 0) { throw "$FilePath $($Arguments -join ' ') failed with exit code $exitCode" }
}

# Runs a native command quietly and reports whether it succeeded. Windows
# PowerShell turns redirected stderr into errors, so this lowers the preference.
function Test-Native([string]$FilePath, [string[]]$Arguments) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $FilePath @Arguments *> $null
        return ($LASTEXITCODE -eq 0)
    } finally {
        $ErrorActionPreference = $previous
    }
}

$started = Get-Date

Write-Step "Syncing source from $MountedSource to $Source"
# Build trees and packages from host builds stay out of the copy.
$excluded = @(Get-ChildItem -LiteralPath $MountedSource -Directory -Force |
    Where-Object { $_.Name -like 'build*' -or $_.Name -in @('bld', 'out', '.vs', '.cache') } |
    ForEach-Object { $_.FullName })
$nodeModules = Join-Path $MountedSource 'docs\node_modules'
if (Test-Path -LiteralPath $nodeModules) { $excluded += $nodeModules }
$robocopyArgs = @($MountedSource, $Source, '/MIR', '/R:2', '/W:2', '/NFL', '/NDL', '/NP', '/NJH', '/NJS')
if ($excluded.Count -gt 0) { $robocopyArgs += '/XD'; $robocopyArgs += $excluded }
& robocopy.exe @robocopyArgs | Out-Host
if ($LASTEXITCODE -ge 8) { throw "robocopy failed with exit code $LASTEXITCODE" }

Write-Step 'Loading the MSVC x64 environment'
$vcvars = 'C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
$environment = & cmd.exe /d /c "call $vcvars >nul && set"
if ($LASTEXITCODE -ne 0) { throw "$vcvars failed" }
foreach ($line in $environment) {
    $separator = $line.IndexOf('=')
    if ($separator -gt 0) {
        [Environment]::SetEnvironmentVariable($line.Substring(0, $separator), $line.Substring($separator + 1), 'Process')
    }
}
# The image's tools come before anything vcvars added, and the build uses the
# image's vcpkg clone, not a copy bundled with Visual Studio.
$env:Path = 'C:\CMake\bin;C:\Ninja;C:\Git\cmd;C:\CUDA\bin;' + $env:Path
$env:VCPKG_ROOT = $VcpkgRoot
$env:CUDA_PATH = 'C:\CUDA'
$env:CUDACXX = 'C:\CUDA\bin\nvcc.exe'
$env:VCPKG_DISABLE_METRICS = '1'
$env:VCPKG_DOWNLOADS = "$VcpkgRoot\downloads"
# A named volume, so built packages survive a new container or image.
$env:VCPKG_DEFAULT_BINARY_CACHE = 'C:\cache\vcpkg-archives'
New-Item -ItemType Directory -Force -Path $env:VCPKG_DOWNLOADS, $env:VCPKG_DEFAULT_BINARY_CACHE | Out-Null

Write-Step 'Checking the vcpkg baseline'
$baseline = (Get-Content -LiteralPath "$Source\vcpkg.json" -Raw | ConvertFrom-Json).'builtin-baseline'
if (-not (Test-Native 'git' @('-C', $VcpkgRoot, 'cat-file', '-e', "$baseline^{commit}"))) {
    Write-Host "Baseline $baseline is newer than the vcpkg clone; updating it."
    Invoke-Native 'git' @('-C', $VcpkgRoot, 'pull', '--ff-only', '--quiet')
    Invoke-Native "$VcpkgRoot\bootstrap-vcpkg.bat" @('-disableMetrics')
}

# Ports fetch these patches from an endpoint that can fail for hours; CI seeds
# them the same way.
$patchDir = Join-Path $Source '.github\vcpkg-downloads'
if (Test-Path -LiteralPath $patchDir) {
    Get-ChildItem -LiteralPath $patchDir -Filter '*.patch' -File |
        Copy-Item -Destination $env:VCPKG_DOWNLOADS -Force
}

if ($Clean -and (Test-Path -LiteralPath $BuildDir)) {
    Write-Step "Removing $BuildDir"
    Remove-Item -LiteralPath $BuildDir -Recurse -Force
}

Write-Step "Configuring $Preset (portable) in $BuildDir"
$configureArgs = @(
    '--preset', $Preset,
    '-B', $BuildDir,
    '-DBUILD_PORTABLE=ON',
    '-DBUILD_PYTHON_STUBS=OFF',
    '-DLFS_VCPKG_CLEAN_AFTER_BUILD=ON',
    "-DLFS_VCPKG_MAX_CONCURRENCY=$Jobs"
)
if ($CudaMinSm) {
    $configureArgs += "-DBUILD_CUDA_MIN_SM=$CudaMinSm"
} else {
    $configureArgs += '-UBUILD_CUDA_MIN_SM'
}
Push-Location -LiteralPath $Source
try {
    Invoke-Native 'cmake' $configureArgs
} finally {
    Pop-Location
}

Write-Step "Building with $Jobs jobs"
Invoke-Native 'cmake' @('--build', $BuildDir, '--parallel', "$Jobs")

Write-Step "Installing the package to $StageDir"
if (Test-Path -LiteralPath $StageDir) { Remove-Item -LiteralPath $StageDir -Recurse -Force }
Invoke-Native 'cmake' @('--install', $BuildDir, '--prefix', $StageDir)
if (-not (Test-Path -LiteralPath "$StageDir\LichtFeld-Studio.exe")) {
    throw "LichtFeld-Studio.exe is missing from $StageDir"
}
# The exe imports these from the CUDA toolkit; without them it only starts on
# machines that have CUDA 12 on PATH.
foreach ($pattern in 'cudart64_*.dll', 'curand64_*.dll') {
    if (-not (Get-ChildItem -Path "$StageDir\bin" -Filter $pattern -ErrorAction SilentlyContinue)) {
        throw "$pattern is missing from $StageDir\bin"
    }
}

Write-Step ('Build finished in {0:hh\:mm\:ss}' -f ((Get-Date) - $started))
