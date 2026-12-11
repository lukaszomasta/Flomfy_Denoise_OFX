# Build the Windows plugin from the repository shared by the host (default \\host.lan\Data, the VM's shared folder).
# The sources are copied to C:\src first (nvcc and Ninja do not like network paths); the build goes to C:\build\win
# and the bundle back to <repo>\build-win. Usage: powershell -ExecutionPolicy Bypass -File build.ps1 [-Repo <path>]
# -AeSdk <After Effects SDK Examples folder>: the After Effects plugin too (default: C:\ae_sdk when it exists).
param([string]$Repo = '\\host.lan\Data', [string]$Src = 'C:\src\Flomfy_Denoise_OFX', [string]$Build = 'C:\build\win',
      [string]$AeSdk = '')
$ErrorActionPreference = 'Stop'
robocopy $Repo $Src /MIR /XD .git build build-win build-mac build-release release scratch dist /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { throw "copy failed: $LASTEXITCODE" }
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath
$cuda = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0'
if (-not $AeSdk -and (Test-Path 'C:\ae_sdk\Headers')) { $AeSdk = 'C:\ae_sdk' }
$ae = if ($AeSdk) { " -DAE_SDK=`"$AeSdk`"" } else { '' }
$cmds = @(
    "`"$vs\VC\Auxiliary\Build\vcvars64.bat`"",
    "cmake -G Ninja -S `"$Src`" -B `"$Build`" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=`"$cuda\bin\nvcc.exe`"$ae",
    "cmake --build `"$Build`" -j"
) -join ' && '
cmd /c $cmds
if ($LASTEXITCODE -ne 0) { throw "build failed: $LASTEXITCODE" }
$out = Join-Path $Repo 'build-win'
robocopy (Join-Path $Build 'FlomfyDenoise.ofx.bundle') (Join-Path $out 'FlomfyDenoise.ofx.bundle') /MIR /NFL /NDL /NJH /NJS /NP | Out-Null
Copy-Item (Join-Path $Build 'fd_cli.exe') $out -Force
if (Test-Path (Join-Path $Build 'ae\FlomfyDenoise.aex')) { Copy-Item (Join-Path $Build 'ae\FlomfyDenoise.aex') $out -Force }
Write-Output "built: $out"
