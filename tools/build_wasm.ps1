# Build glass-cortex.wasm for the web worker (Emscripten required).
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$emsdkRoot = $env:EMSDK
if (-not $emsdkRoot) {
    foreach ($candidate in @(
        "$env:USERPROFILE\emsdk",
        "C:\emsdk",
        "$root\vendor-local\emsdk"
    )) {
        $emscriptenDir = "$candidate\upstream\emscripten"
        if ((Test-Path "$emscriptenDir\emcmake.bat") -or (Test-Path "$emscriptenDir\emcc.exe") -or (Test-Path "$emscriptenDir\emcmake.py")) {
            $emsdkRoot = $candidate
            break
        }
    }
}
if (-not $emsdkRoot) {
    Write-Error @"
Emscripten not found. Install once:
  git clone https://github.com/emscripten-core/emsdk.git $env:USERPROFILE\emsdk
  cd $env:USERPROFILE\emsdk
  .\emsdk install latest
  .\emsdk activate latest
  .\emsdk_env.ps1
Then re-run: py -3 tools/model.py --fetch; .\tools\build_wasm.ps1
"@
}
& "$emsdkRoot\emsdk_env.ps1" | Out-Null
$buildDir = Join-Path $root "build-wasm"
$outDir = Join-Path $root "public\wasm"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$generator = @()
if (Get-Command ninja -ErrorAction SilentlyContinue) {
    $generator = @("-G", "Ninja")
} elseif (Test-Path "${env:ProgramFiles}\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe") {
    $env:PATH = "${env:ProgramFiles}\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;" + $env:PATH
    $generator = @("-G", "Ninja")
} else {
    $generator = @("-G", "Ninja")
    Write-Warning "Install Ninja (choco install ninja) if configure fails."
}
emcmake cmake @generator -S (Join-Path $root "engine") -B $buildDir -DCMAKE_BUILD_TYPE=Release
cmake --build $buildDir
foreach ($name in @("glass-cortex.js", "glass-cortex.wasm")) {
    $src = Join-Path $buildDir $name
    if (-not (Test-Path $src)) { Write-Error "Missing $src" }
    Copy-Item $src $outDir -Force
}
Write-Host "WASM build copied to public/wasm/"