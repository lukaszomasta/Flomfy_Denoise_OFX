# Copy the Windows build into dist\FlomfyDenoise.ofx.bundle\Contents\Win64 (see tools/make_dist.sh).
# Usage (from the repository): powershell -ExecutionPolicy Bypass -File tools\make_dist.ps1 [-Build build-win] [-Rev <commit>]
param([string]$Build = 'build-win', [string]$Rev = '')
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$bundle = 'dist\FlomfyDenoise.ofx.bundle'
$src = Join-Path $Build 'FlomfyDenoise.ofx.bundle\Contents\Win64\FlomfyDenoise.ofx'
if (-not (Test-Path $src)) { throw "build first: cmake --build $Build --config Release" }
$dst = Join-Path $bundle 'Contents\Win64'
New-Item -ItemType Directory -Force $dst, (Join-Path $bundle 'Contents\Resources') | Out-Null
Copy-Item $src (Join-Path $dst 'FlomfyDenoise.ofx') -Force
Copy-Item 'licenses\LICENSE.txt', 'licenses\THIRD_PARTY_NOTICES.txt' (Join-Path $bundle 'Contents\Resources') -Force
if (-not $Rev) {
    $Rev = (git rev-parse --short HEAD 2>$null)
    if (-not $Rev) { $Rev = 'unknown' }
}
$file = Join-Path $bundle 'BUILT_FROM'
$lines = @()
if (Test-Path $file) { $lines = Get-Content $file | Where-Object { $_ -and $_ -notmatch '^Win64 ' -and $_ -notmatch '^[0-9a-f]{7,}$' } }
$lines += "Win64 $Rev"
# LF line ends, as the other platforms write it
[IO.File]::WriteAllText((Resolve-Path $bundle).Path + '\BUILT_FROM', (($lines | Sort-Object) -join "`n") + "`n")
Get-ChildItem $dst
Get-Content $file
