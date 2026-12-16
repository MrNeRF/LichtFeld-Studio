<#
Installs the CUDA toolkit components LichtFeld Studio builds against from
NVIDIA's redistributable archives, checking each archive against the SHA-256
in the release manifest. Run by docker/windows/Dockerfile.
#>
[CmdletBinding()]
param(
    # CUDA release, as in redistrib_<Version>.json, e.g. 12.8.0.
    [Parameter(Mandatory = $true)] [string]$Version,
    [Parameter(Mandatory = $true)] [string]$Destination,
    # Space-separated component names from the release manifest.
    [Parameter(Mandatory = $true)] [string]$Components
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$baseUrl = 'https://developer.download.nvidia.com/compute/cuda/redist/'
$work = Join-Path $env:TEMP 'cuda-redist'
New-Item -ItemType Directory -Force -Path $work, $Destination | Out-Null

function Get-Download([string]$Url, [string]$Path) {
    & curl.exe -fsSL --retry 5 --retry-delay 5 -o $Path $Url
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $Url" }
}

$manifestPath = Join-Path $work 'redistrib.json'
Get-Download "${baseUrl}redistrib_$Version.json" $manifestPath
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json

foreach ($name in ($Components -split '\s+' | Where-Object { $_ })) {
    $component = $manifest.$name
    if (-not $component) { throw "CUDA $Version has no component named $name" }
    $archive = $component.'windows-x86_64'
    if (-not $archive) { throw "CUDA component $name has no windows-x86_64 archive" }

    Write-Host ('CUDA {0} {1}' -f $name, $component.version)
    $relPath = [string]$archive.relative_path
    if (-not $relPath -or $relPath -match '://|^\s*[/\\]|(^|[/\\])\.\.($|[/\\])') {
        throw "Invalid CUDA archive relative_path for ${name}: $relPath"
    }
    $expectedHash = [string]$archive.sha256
    if ($expectedHash -notmatch '^[0-9a-fA-F]{64}$') {
        throw "Invalid CUDA archive SHA-256 for ${name}: $expectedHash"
    }
    $zip = Join-Path $work ([IO.Path]::GetFileName($relPath))
    Get-Download ($baseUrl + $relPath) $zip
    $hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
    if ($hash -ne $expectedHash.ToUpperInvariant()) { throw "SHA-256 mismatch for $zip" }

    $extracted = Join-Path $work $name
    New-Item -ItemType Directory -Force -Path $extracted | Out-Null
    & tar.exe -xf $zip -C $extracted
    if ($LASTEXITCODE -ne 0) { throw "Could not extract $zip" }

    # An archive holds one <name>-windows-x86_64-<version>-archive folder with
    # bin, include, lib and so on. Merge that folder into the toolkit root.
    $children = @(Get-ChildItem -LiteralPath $extracted)
    $root = if ($children.Count -eq 1 -and $children[0].PSIsContainer) { $children[0].FullName } else { $extracted }
    & robocopy.exe $root $Destination /E /NFL /NDL /NJH /NJS /NP /XF LICENSE
    if ($LASTEXITCODE -ge 8) { throw "Could not copy $name into $Destination (robocopy $LASTEXITCODE)" }

    Remove-Item -LiteralPath $zip, $extracted -Recurse -Force
}

Remove-Item -LiteralPath $work -Recurse -Force

$nvcc = Join-Path $Destination 'bin\nvcc.exe'
if (-not (Test-Path -LiteralPath $nvcc)) { throw "nvcc.exe is missing from $Destination\bin" }
& $nvcc --version
if ($LASTEXITCODE -ne 0) { throw 'nvcc --version failed' }
