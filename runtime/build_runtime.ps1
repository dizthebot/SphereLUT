# Build standalone Zero-Python C++20 SphereLUT / K(4) Runtime (spherelut-cli.exe & spherelut-bench.exe)
# Uses MSVC 2022 BuildTools with /O2 /arch:AVX512 /std:c++20 /EHsc /W3 (<= 4 build threads!)

$ErrorActionPreference = 'Stop'
$RuntimeDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildDir = Join-Path $RuntimeDir 'build'
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

$VcvarsCandidates = @(
    'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat',
    'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat',
    'C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat',
    'C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat'
)
$Vcvars = $VcvarsCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Vcvars) {
    throw "Could not locate MSVC 2022 vcvars64.bat"
}

$CliOut = Join-Path $BuildDir 'spherelut-cli.exe'
$BenchOut = Join-Path $BuildDir 'spherelut-bench.exe'
$CliNew = Join-Path $BuildDir 'spherelut-cli.new.exe'
$BenchNew = Join-Path $BuildDir 'spherelut-bench.new.exe'
$SrcCli = Join-Path $RuntimeDir 'spherelut_cli.cpp'
$SrcCpu = Join-Path $RuntimeDir 'spherelut_avx512_decode.cpp'
$SrcCu = Join-Path $RuntimeDir 'spherelut_sm89_decode.cu'
$DstCu = Join-Path $BuildDir 'spherelut_sm89_decode.cu'

$ObjCliDir = Join-Path $BuildDir 'obj_cli'
$ObjBenchDir = Join-Path $BuildDir 'obj_bench'
New-Item -ItemType Directory -Force -Path $ObjCliDir, $ObjBenchDir | Out-Null

Write-Host "[build] Compiling spherelut-cli.exe (AVX-512 C++20, single-threaded cl.exe)..."
$CmdCli = "`"$Vcvars`" >nul && cl /nologo /O2 /arch:AVX512 /std:c++20 /EHsc /W3 /I`"$RuntimeDir`" /Fo`"$ObjCliDir\\`" /Fe`"$CliNew`" `"$SrcCli`" `"$SrcCpu`""
cmd /c $CmdCli
if ($LASTEXITCODE -ne 0) { throw "MSVC compile failed for spherelut-cli.exe (rc=$LASTEXITCODE)" }
Move-Item -Force $CliNew $CliOut

Write-Host "[build] Compiling spherelut-bench.exe (AVX-512 C++20, single-threaded cl.exe)..."
$CmdBench = "`"$Vcvars`" >nul && cl /nologo /O2 /arch:AVX512 /std:c++20 /EHsc /W3 /DSPHERELUT_DEFAULT_BENCH=1 /I`"$RuntimeDir`" /Fo`"$ObjBenchDir\\`" /Fe`"$BenchNew`" `"$SrcCli`" `"$SrcCpu`""
cmd /c $CmdBench
if ($LASTEXITCODE -ne 0) { throw "MSVC compile failed for spherelut-bench.exe (rc=$LASTEXITCODE)" }
Move-Item -Force $BenchNew $BenchOut

Copy-Item -Force $SrcCu $DstCu

Write-Host "[build] Built successfully:"
Get-Item $CliOut, $BenchOut, $DstCu | Select-Object Name, Length, LastWriteTime | Format-Table -AutoSize
