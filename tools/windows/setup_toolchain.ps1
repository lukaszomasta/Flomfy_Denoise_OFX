# Windows build machine setup (run once, as administrator): Visual Studio 2022 Build Tools (MSVC, Windows SDK,
# CMake, Ninja), CUDA 13.0.1 compiler and runtime (as on Linux: nvcc 13.0.88), Python with numpy (tools/check_ref.py).
# -SkipVS / -SkipPython: for machines that have them (GitHub's Windows runners have VS 2022 and Python).
param([switch]$SkipVS, [switch]$SkipPython)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$dl = 'C:\setup'
New-Item -ItemType Directory -Force $dl | Out-Null

function Get-File($url, $out, $md5) {
    if (-not (Test-Path $out)) { Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $out }
    if ($md5) {
        $h = (Get-FileHash $out -Algorithm MD5).Hash.ToLower()
        if ($h -ne $md5) { Remove-Item $out; throw "checksum mismatch: $out ($h)" }
    }
}

# Visual Studio 2022 Build Tools (CUDA 13.0 supports VS 2019 / 2022)
if (-not $SkipVS) {
Get-File 'https://aka.ms/vs/17/release/vs_BuildTools.exe' "$dl\vs_BuildTools.exe" $null
$p = Start-Process "$dl\vs_BuildTools.exe" -Wait -PassThru -ArgumentList @(
    '--quiet', '--wait', '--norestart', '--nocache',
    '--add', 'Microsoft.VisualStudio.Workload.VCTools',
    '--add', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
    '--add', 'Microsoft.VisualStudio.Component.Windows11SDK.22621',
    '--add', 'Microsoft.VisualStudio.Component.VC.CMake.Project')
if ($p.ExitCode -ne 0 -and $p.ExitCode -ne 3010) { throw "Build Tools install failed: $($p.ExitCode)" }
}

# CUDA 13.0.1 (network installer; MD5 from NVIDIA's md5sum.txt), compiler and runtime only
Get-File 'https://developer.download.nvidia.com/compute/cuda/13.0.1/network_installers/cuda_13.0.1_windows_network.exe' `
    "$dl\cuda_13.0.1_windows_network.exe" '2957c5a28cbf08ada0dbd50feb70144f'
$p = Start-Process "$dl\cuda_13.0.1_windows_network.exe" -Wait -PassThru -ArgumentList @(
    '-s', '-n', 'nvcc_13.0', 'cudart_13.0', 'crt_13.0', 'nvvm_13.0', 'nvptxcompiler_13.0', 'nvfatbin_13.0',
    'nvjitlink_13.0', 'cuobjdump_13.0', 'thrust_13.0', 'visual_studio_integration_13.0')
if ($p.ExitCode -ne 0) { throw "CUDA install failed: $($p.ExitCode)" }

# Python + numpy
if (-not $SkipPython) {
Get-File 'https://www.python.org/ftp/python/3.12.8/python-3.12.8-amd64.exe' "$dl\python-3.12.8-amd64.exe" $null
$p = Start-Process "$dl\python-3.12.8-amd64.exe" -Wait -PassThru -ArgumentList @('/quiet', 'InstallAllUsers=1', 'PrependPath=1', 'Include_test=0')
if ($p.ExitCode -ne 0) { throw "Python install failed: $($p.ExitCode)" }
& 'C:\Program Files\Python312\python.exe' -m pip install --quiet numpy
}

'toolchain ready' | Out-File "$dl\ready.txt"
