# Compile the real Android test cases against the optimized ndk-build archives.
# Without -Serial this only builds. No app, game or save path is accessed.
[CmdletBinding()]
param(
    [ValidateSet('arm64-v8a', 'x86_64')] [string]$Abi = 'arm64-v8a',
    [switch]$IncludeCpu,
    [string]$Serial,
    [string]$Sdk = $env:ANDROID_HOME,
    [string]$NativeBuildDirectory,
    [string]$OutputDirectory = (Join-Path ([IO.Path]::GetTempPath()) 'xenios-native-tests')
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
if (!$Sdk) { $Sdk = "$env:LOCALAPPDATA\Android\Sdk" }
$bin = Join-Path $Sdk 'ndk\25.0.8775105\toolchains\llvm\prebuilt\windows-x86_64\bin'
$adb = Join-Path $Sdk 'platform-tools\adb.exe'
if (!$NativeBuildDirectory) {
    $base = Join-Path $root 'android\android_studio_project\app\build\intermediates\cxx\Debug'
    $so = Get-ChildItem "$base\*\obj\local\$Abi\libxenia-app.so" -File |
        Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
    if (!$so) { throw "Build the optimized native APK for $Abi first." }
    $NativeBuildDirectory = $so.Directory.FullName
}
$lib = (Resolve-Path -LiteralPath $NativeBuildDirectory).Path
Write-Host "Linking $Abi archives in $lib"
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$dir = (Resolve-Path -LiteralPath $OutputDirectory).Path
$exe = Join-Path $dir "xenios-tests-$Abi"
[string[]]$arch = if ($Abi -eq 'arm64-v8a') {
    @('--target=aarch64-linux-android24')
} else {
    @('--target=x86_64-linux-android24', '-mavx')
}
$tests = @(
    'tools/android/native_test_main.cc'
    'tools/android/game_launch_test.cc'
    'tools/android/kernel_wait_test.cc'
    'src/xenia/base/testing/android_launch_test.cc'
    'src/xenia/base/testing/threading_test.cc'
    'src/xenia/testing/guest_page_test.cc'
    'src/xenia/testing/save_state_phase2_test.cc'
    'tools/android/shared_memory_test.cc'
    'tools/android/texture_descriptor_test.cc'
)
if ($IncludeCpu) {
    $tests += 'tools/android/jit_memory_test.cc'
    $tests += Get-ChildItem "$root\src\xenia\cpu\testing\*_test.cc" -File |
        Sort-Object Name | Select-Object -ExpandProperty FullName
}
$libraries = Get-ChildItem "$lib\*.a" -File | Sort-Object Name |
    Select-Object -ExpandProperty FullName
Push-Location $root
try {
    & "$bin\clang++.exe" @arch -std=c++20 -DUSE_CPP17 -DNDEBUG -DXE_TEST_LINKED_SHA256 -O2 -ffunction-sections -fdata-sections `
        -DVULKAN_HPP_NO_TO_STRING -I. -Isrc -Ithird_party -Ithird_party/disruptorplus/include `
        -Ithird_party/Vulkan-Headers/include `
        -Ithird_party/oaknut/include -Ithird_party/xbyak -Wno-ambiguous-reversed-operator `
        @tests '-Wl,--start-group' @libraries '-Wl,--end-group' -lOpenSLES -llog -landroid -ldl -latomic -lz `
        -static-libstdc++ '-Wl,--gc-sections,-z,max-page-size=16384' -o $exe
    if ($LASTEXITCODE) { throw 'Native test build failed.' }
    & "$bin\llvm-strip.exe" $exe
    if ($LASTEXITCODE) { throw 'Unable to strip test binary.' }
} finally {
    Pop-Location
}
if (!$Serial) { Write-Host "Built $exe"; return }
$deviceAbi = & $adb -s $Serial shell getprop ro.product.cpu.abilist
if ($LASTEXITCODE -or ($deviceAbi.Trim() -split ',') -notcontains $Abi) {
    throw "Select the matching ABI for $Serial (reported $deviceAbi)."
}
if (($deviceAbi.Trim() -split ',')[0] -ne $Abi) {
    Write-Warning "The secondary ABI $Abi may use binary translation."
}
$remote = '/data/local/tmp/xenios-tests-' + [Guid]::NewGuid().ToString('N')
& $adb -s $Serial shell "mkdir $remote && getconf PAGE_SIZE"
if ($LASTEXITCODE) { throw 'Unable to create the temporary test directory.' }
try {
    & $adb -s $Serial push $exe "$remote/tests"
    if ($LASTEXITCODE) { throw 'Unable to stage the test binary.' }
    & $adb -s $Serial shell "cd $remote && chmod 700 tests && TMPDIR=$remote timeout 360 ./tests -r compact"
    if ($LASTEXITCODE) { throw "Native test run failed with exit code $LASTEXITCODE." }
} finally {
    & $adb -s $Serial shell "rm -f $remote/tests && rmdir $remote"
}
