<#
.SYNOPSIS
    Compiles and links the native Windows Vulkan Odin2 Portal simulator (odin_sim_win.exe).
#>
param(
    [string]$SourceRoot = 'E:\xbox360emu-build\XeniOS-source',
    [switch]$RebuildLibs
)

$ErrorActionPreference = 'Stop'

$vsVars = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
$msbuild = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\MSBuild\Current\Bin\amd64\MSBuild.exe'
$libDir = Join-Path $SourceRoot 'build\bin\Windows-x86_64\Release'
$outExe = Join-Path $libDir 'odin_sim_win.exe'
$srcCpp = Join-Path $SourceRoot 'tools\windows\odin_sim_win.cc'
$objDir = Join-Path $SourceRoot 'build\obj\Windows-x86_64\Release\odin_sim_win'
New-Item -ItemType Directory -Force $objDir | Out-Null

if ($RebuildLibs) {
    $props = Join-Path $objDir 'win_vulkan_override.props'
    @'
<Project xmlns="http://schemas.microsoft.com/developer/msbuild/2003">
  <ItemDefinitionGroup>
    <ClCompile>
      <AdditionalIncludeDirectories>%(AdditionalIncludeDirectories);C:\VulkanSDK\1.4.341.1\Include</AdditionalIncludeDirectories>
      <PreprocessorDefinitions>XE_SPIRV_TOOLS_STUBBED=1;%(PreprocessorDefinitions)</PreprocessorDefinitions>
      <AdditionalOptions>/experimental:c11atomics %(AdditionalOptions)</AdditionalOptions>
    </ClCompile>
    <Lib>
      <AdditionalDependencies></AdditionalDependencies>
      <AdditionalLibraryDirectories>%(AdditionalLibraryDirectories);C:\VulkanSDK\1.4.341.1\Lib</AdditionalLibraryDirectories>
    </Lib>
    <Link>
      <AdditionalLibraryDirectories>%(AdditionalLibraryDirectories);C:\VulkanSDK\1.4.341.1\Lib</AdditionalLibraryDirectories>
    </Link>
  </ItemDefinitionGroup>
</Project>
'@ | Set-Content -Path $props -Encoding UTF8
    foreach ($p in @('xenia-base.vcxproj','xenia-core.vcxproj','xenia-cpu.vcxproj','xenia-cpu-backend-x64.vcxproj','xenia-ui.vcxproj','xenia-ui-vulkan.vcxproj','xenia-gpu.vcxproj','xenia-gpu-vulkan.vcxproj','xenia-kernel.vcxproj','xenia-vfs.vcxproj','xenia-apu.vcxproj','xenia-apu-nop.vcxproj','xenia-hid.vcxproj','xenia-hid-nop.vcxproj','xenia-patcher.vcxproj')) {
        & $msbuild (Join-Path $SourceRoot "build\$p") /p:Configuration="Release Windows-x86_64" /p:Platform=x64 /p:ForceImportAfterCppTargets="$props" /m /v:minimal /nologo
        if ($LASTEXITCODE -ne 0) { throw "MSBuild failed for $p" }
    }
}

$libs = @(
    'xenia-core.lib',
    'xenia-kernel.lib',
    'xenia-gpu-vulkan.lib',
    'xenia-gpu.lib',
    'xenia-ui-vulkan.lib',
    'xenia-ui.lib',
    'xenia-cpu-backend-x64.lib',
    'xenia-cpu.lib',
    'xenia-apu-nop.lib',
    'xenia-apu.lib',
    'xenia-hid-nop.lib',
    'xenia-hid-skylander.lib',
    'xenia-hid.lib',
    'xenia-vfs.lib',
    'xenia-patcher.lib',
    'xenia-base.lib',
    'libavformat.lib',
    'libavcodec.lib',
    'libavutil.lib',
    'glslang-spirv.lib',
    'dxbc.lib',
    'imgui.lib',
    'fmt.lib',
    'snappy.lib',
    'xxhash.lib',
    'zarchive.lib',
    'zlib-ng.lib',
    'zstd.lib',
    'mspack.lib',
    'pugixml.lib',
    'aes_128.lib',
    'capstone.lib',
    'libusb.lib'
)

$sysLibs = @(
    'user32.lib', 'gdi32.lib', 'shell32.lib', 'ole32.lib', 'advapi32.lib',
    'winmm.lib', 'ntdll.lib', 'ws2_32.lib', 'wsock32.lib', 'comctl32.lib',
    'shcore.lib', 'shlwapi.lib', 'dxguid.lib', 'dxgi.lib', 'bcrypt.lib', 'dwmapi.lib',
    'setupapi.lib', 'cfgmgr32.lib', 'version.lib', 'imm32.lib', 'crypt32.lib'
)

$objFile = Join-Path $objDir 'odin_sim_win.obj'
$rspCompile = Join-Path $objDir 'compile.rsp'
$rspLink = Join-Path $objDir 'link.rsp'

$compileArgs = @(
    '/nologo', '/c', '/O2', '/MD', '/std:c++20', '/EHsc', '/arch:AVX',
    '/Gw', '/utf-8', '/Zc:__cplusplus', '/Zc:preprocessor', '/wd4201', '/W3',
    '/DVULKAN_HPP_NO_TO_STRING',
    '/DIMGUI_DISABLE_OBSOLETE_FUNCTIONS',
    '/DIMGUI_DISABLE_DEFAULT_FONT',
    '/DIMGUI_USE_STB_SPRINTF',
    '/DUSE_CPP17',
    '/DNDEBUG',
    '/D_NO_DEBUG_HEAP=1',
    '/D_CRT_NONSTDC_NO_DEPRECATE',
    '/D_CRT_SECURE_NO_WARNINGS',
    '/DWIN32',
    '/D_WIN64=1',
    '/D_AMD64=1',
    '/DXE_SPIRV_TOOLS_STUBBED=1',
    "/I`"$SourceRoot`"",
    "/I`"$SourceRoot\src`"",
    "/I`"$SourceRoot\third_party`"",
    "/I`"$SourceRoot\third_party\Vulkan-Headers\include`"",
    "/I`"$SourceRoot\third_party\glslang`"",
    "/I`"$SourceRoot\third_party\fmt\include`"",
    "/I`"$SourceRoot\third_party\tomlplusplus\include`"",
    "/I`"$SourceRoot\third_party\cxxopts\include`"",
    "/Fo`"$objFile`"",
    "`"$srcCpp`""
)
$compileArgs -join "`r`n" | Set-Content -Path $rspCompile -Encoding ASCII

$linkArgs = @(
    '/nologo',
    '/SUBSYSTEM:CONSOLE',
    '/OPT:REF',
    '/OPT:ICF',
    '/LTCG',
    '/STACK:8388608',
    "/LIBPATH:`"$libDir`"",
    "/OUT:`"$outExe`"",
    "`"$objFile`""
) + $libs + $sysLibs
$linkArgs -join "`r`n" | Set-Content -Path $rspLink -Encoding ASCII

$cmd = "`"$vsVars`" >nul && cl.exe @`"$rspCompile`" && link.exe @`"$rspLink`""
& cmd.exe /c $cmd
if ($LASTEXITCODE -ne 0) {
    throw "Compile/link failed with exit code $LASTEXITCODE"
}
Write-Host "Built successfully: $outExe"
Get-Item $outExe | Select-Object FullName, Length, LastWriteTime
