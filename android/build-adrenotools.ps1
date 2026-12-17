# Builds only helper libraries, never a GPU driver. Run from any directory.
param(
    [string]$SdkRoot = "$env:LOCALAPPDATA\Android\Sdk",
    [string]$OutputRoot = "$PSScriptRoot\android_studio_project\app\build\adrenotools"
)
$ErrorActionPreference = 'Stop'
$sourceRoot = (Resolve-Path "$PSScriptRoot\..\third_party\libadrenotools").Path
$expectedRevision = '8fae8ce254dfc1344527e05301e43f37dea2df80'
$actualRevision = & git -C $sourceRoot rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $actualRevision -ne $expectedRevision) {
    throw "Expected libadrenotools revision $expectedRevision; found $actualRevision"
}
$expectedLinkerRevision = 'aa3975893d83ef1bc84c321ec60c65fbf1287887'
$actualLinkerRevision = & git -C "$sourceRoot\lib\linkernsbypass" rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $actualLinkerRevision -ne $expectedLinkerRevision) {
    throw "Expected linkernsbypass revision $expectedLinkerRevision"
}
$cmakeBin = Join-Path $SdkRoot 'cmake\3.22.1\bin'
$ndkRoot = Join-Path $SdkRoot 'ndk\25.0.8775105'
$buildDir = Join-Path $OutputRoot 'cmake-arm64-v8a'
$jniDir = Join-Path $OutputRoot 'jniLibs\arm64-v8a'
$configureArgs = @('-S', $sourceRoot, '-B', $buildDir, '-G', 'Ninja',
    "-DCMAKE_MAKE_PROGRAM=$cmakeBin\ninja.exe",
    "-DCMAKE_TOOLCHAIN_FILE=$ndkRoot\build\cmake\android.toolchain.cmake",
    '-DANDROID_ABI=arm64-v8a', '-DANDROID_PLATFORM=android-28',
    '-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-z,max-page-size=16384',
    '-DANDROID_STL=c++_static', '-DCMAKE_BUILD_TYPE=Release', '-DBUILD_SHARED_LIBS=ON')
& "$cmakeBin\cmake.exe" @configureArgs
if ($LASTEXITCODE -ne 0) { throw 'adrenotools CMake configure failed' }
& "$cmakeBin\cmake.exe" --build $buildDir --parallel
if ($LASTEXITCODE -ne 0) { throw 'adrenotools build failed' }
New-Item -ItemType Directory -Force -Path $jniDir | Out-Null
foreach ($library in @('adrenotools', 'main_hook', 'hook_impl', 'file_redirect_hook', 'gsl_alloc_hook')) {
    $relativePath = if ($library -eq 'adrenotools') { "lib$library.so" } else { "src\hook\lib$library.so" }
    Copy-Item -LiteralPath (Join-Path $buildDir $relativePath) -Destination $jniDir -Force
}
