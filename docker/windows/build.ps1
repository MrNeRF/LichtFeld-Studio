<#
.SYNOPSIS
Builds LichtFeld Studio for Windows inside a Windows Docker container.

.DESCRIPTION
On first use, builds the toolchain image from docker/windows/Dockerfile
(MSVC 2022, CUDA 12.8, CMake, Ninja, vcpkg). Then compiles this repository in
a container named lichtfeld-win-build and copies a portable package
(LichtFeld-Studio.exe with its DLLs, the nightly layout) to
<OutputDir>\<Configuration>.

The container keeps its build tree between runs, so later builds recompile
only what changed. Built vcpkg packages are also kept in the
lichtfeld-win-vcpkg-cache volume, which survives -NewContainer and
-RebuildImage. No GPU is needed to build.

See docker/windows/README.md for the one-time Docker Desktop setup.

.EXAMPLE
.\docker\windows\build.ps1

.EXAMPLE
.\docker\windows\build.ps1 -Configuration RelWithDebInfo -Jobs 16
#>
[CmdletBinding()]
param(
    [ValidateSet('Release', 'RelWithDebInfo')]
    [string]$Configuration = 'Release',

    # The package lands in <OutputDir>\<Configuration>, replacing an earlier one.
    # Defaults to build-windows-docker in the repository (ignored by git).
    [string]$OutputDir = '',

    # Parallel compile jobs. nvcc needs a few GB of memory per job.
    [ValidateRange(1, 256)]
    [int]$Jobs = 12,

    # Memory and CPUs of the container. Applied when it is created: pass
    # -NewContainer to change them for an existing one.
    [string]$Memory = '48g',
    [ValidateRange(1, 256)]
    [int]$CpuCount = 24,

    # Lowest GPU architecture for the PTX build, e.g. 86 for RTX 30xx. Empty
    # keeps the project default, which also runs on older GPUs.
    [ValidatePattern('^$|^[0-9]+$')]
    [string]$CudaMinSm = '',

    # Delete the build tree in the container first.
    [switch]$Clean,
    # Replace the container, discarding its build tree.
    [switch]$NewContainer,
    # Rebuild the toolchain image, e.g. after editing the Dockerfile.
    [switch]$RebuildImage,

    [ValidateSet('hyperv', 'process')]
    [string]$Isolation = 'hyperv',
    [string]$BaseImage = 'mcr.microsoft.com/windows/servercore:ltsc2022',
    [switch]$SkipDiskCheck
)

$ErrorActionPreference = 'Stop'

$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
if (-not $OutputDir) { $OutputDir = Join-Path $RepoRoot 'build-windows-docker' }
$Image = 'lichtfeld-win-build:latest'
$Container = 'lichtfeld-win-build'
$CacheVolume = 'lichtfeld-win-vcpkg-cache'

function Write-Step([string]$Message) {
    Write-Host ''
    Write-Host ('[{0:HH:mm:ss}] {1}' -f (Get-Date), $Message) -ForegroundColor Cyan
}

# Runs docker and returns its exit code. Docker reports progress on stderr,
# which Windows PowerShell would turn into errors, so the preference is lowered.
function Invoke-Docker([string[]]$Arguments, [switch]$Quiet) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        if ($Quiet) { & docker @Arguments *> $null } else { & docker @Arguments | Out-Host }
        return $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
}

# Runs docker and returns its trimmed output, or $null if it failed.
function Get-DockerOutput([string[]]$Arguments) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $output = & docker @Arguments 2> $null
        if ($LASTEXITCODE -ne 0) { return $null }
        return (($output | Out-String).Trim())
    } finally {
        $ErrorActionPreference = $previous
    }
}

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw 'docker was not found on PATH. Install Docker Desktop.'
}

$osType = Get-DockerOutput @('info', '--format', '{{.OSType}}')
if (-not $osType) {
    throw 'Docker is not responding. Start Docker Desktop and try again.'
}
if ($osType -ne 'windows') {
    throw ("Docker Desktop is running Linux containers. Switch it to Windows containers " +
        "(tray icon > Switch to Windows containers...) or run:`n" +
        "  & 'C:\Program Files\Docker\Docker\DockerCli.exe' -SwitchWindowsEngine")
}

if (-not $SkipDiskCheck) {
    $dockerRoot = Get-DockerOutput @('info', '--format', '{{.DockerRootDir}}')
    if ($dockerRoot -match '^[A-Za-z]:') {
        $freeGB = [math]::Floor((Get-PSDrive -Name $dockerRoot.Substring(0, 1)).Free / 1GB)
        $setup = ('Docker keeps Windows images and containers in {0}, which has {1} GB free. ' +
            'The toolchain image and a full build need about 100 GB. See docker/windows/README.md ' +
            'to move it to a larger drive, or pass -SkipDiskCheck.') -f $dockerRoot, $freeGB
        if ($freeGB -lt 40) { throw $setup }
        if ($freeGB -lt 100) { Write-Warning $setup }
    }
}

$stopwatch = [Diagnostics.Stopwatch]::StartNew()

$imageId = Get-DockerOutput @('image', 'inspect', '--format', '{{.Id}}', $Image)
if ($RebuildImage -or -not $imageId) {
    Write-Step "Building the toolchain image $Image"
    $code = Invoke-Docker @('build', '--isolation', $Isolation, '--memory', '8g',
        '--build-arg', "BASE_IMAGE=$BaseImage", '--tag', $Image, $PSScriptRoot)
    if ($code -ne 0) { throw "docker build failed with exit code $code" }
    $imageId = Get-DockerOutput @('image', 'inspect', '--format', '{{.Id}}', $Image)
}

$containerImageId = Get-DockerOutput @('container', 'inspect', '--format', '{{.Image}}', $Container)
$containerSource = if ($containerImageId) {
    Get-DockerOutput @('container', 'inspect', '--format', '{{range .Mounts}}{{if eq .Destination "C:\\src"}}{{.Source}}{{end}}{{end}}', $Container)
} else {
    $null
}
$sourceChanged = $containerImageId -and (
    -not $containerSource -or
    $containerSource.TrimEnd('\', '/') -ine $RepoRoot.TrimEnd('\', '/')
)
if ($containerImageId -and ($NewContainer -or $containerImageId -ne $imageId -or $sourceChanged)) {
    if (-not $NewContainer) {
        if ($containerImageId -ne $imageId) {
            Write-Host 'The toolchain image changed; replacing the build container. The vcpkg package cache is kept.'
        } elseif ($sourceChanged) {
            Write-Host "Repository path changed ($containerSource -> $RepoRoot); replacing the build container. The vcpkg package cache is kept."
        }
    }
    Write-Step "Removing container $Container"
    Invoke-Docker -Quiet @('rm', '--force', $Container) | Out-Null
    $containerImageId = $null
}
if (-not $containerImageId) {
    Write-Step "Creating container $Container ($Memory memory, $CpuCount CPUs)"
    $code = Invoke-Docker @('create', '--name', $Container, '--isolation', $Isolation,
        '--memory', $Memory, '--cpu-count', "$CpuCount", '--storage-opt', 'size=200GB',
        '--volume', "${RepoRoot}:C:\src:ro", '--volume', "${CacheVolume}:C:\cache", $Image)
    if ($code -ne 0) { throw "docker create failed with exit code $code" }
}

$running = $false
try {
    Write-Step "Starting $Container"
    $code = Invoke-Docker -Quiet @('start', $Container)
    if ($code -ne 0) { throw "docker start failed with exit code $code" }
    $running = $true

    $buildArgs = @('exec', $Container, 'powershell', '-NoLogo', '-NoProfile', '-ExecutionPolicy', 'Bypass',
        '-File', 'C:\src\docker\windows\container-build.ps1', '-Configuration', $Configuration, '-Jobs', "$Jobs")
    if ($CudaMinSm) { $buildArgs += @('-CudaMinSm', $CudaMinSm) }
    if ($Clean) { $buildArgs += '-Clean' }
    $code = Invoke-Docker $buildArgs
    if ($code -ne 0) { throw "The build failed with exit code $code. The container keeps its state; rerun to continue." }
} finally {
    # Hyper-V containers hold their memory while running, and docker cp
    # needs a stopped container.
    if ($running) {
        Write-Step "Stopping $Container"
        Invoke-Docker -Quiet @('stop', '--time', '2', $Container) | Out-Null
    }
}

$target = Join-Path $OutputDir $Configuration
Write-Step "Copying the package to $target"
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
if (Test-Path -LiteralPath $target) { Remove-Item -LiteralPath $target -Recurse -Force }
$code = Invoke-Docker @('cp', "${Container}:C:\stage\$Configuration", $OutputDir)
if ($code -ne 0) { throw "docker cp failed with exit code $code" }

Write-Step ('Done in {0:hh\:mm\:ss}. Run {1}' -f $stopwatch.Elapsed, (Join-Path $target 'LichtFeld-Studio.exe'))
