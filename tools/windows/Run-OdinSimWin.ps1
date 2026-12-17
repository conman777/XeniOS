<#
.SYNOPSIS
Run one or more Xbox 360 games or cross-architecture Odin2 Portal .xes save states
directly on native Windows Vulkan (odin_sim_win.exe — zero Android VM overhead),
score every capture with odin_perf_model.py, and emit Odin2 Portal (Adreno 740 @ 680 MHz)
frame-time, FPS, and bottleneck predictions.

.EXAMPLE
# Single Halo: Reach heavy scene restored from an Odin2 Portal ARM64 .xes checkpoint:
.\tools\windows\Run-OdinSimWin.ps1 `
    -GamePath 'E:\xbox360emu-build\iso\halo_reach.iso' `
    -XesPath 'C:\Users\conor\OneDrive\Personal\Documents\xbox360emu\scratch\halo-reach-gpu-opt-v5\slot-backups\gameplay_hud.xes' `
    -SceneName 'reach-gameplay_hud'

.EXAMPLE
# Bulk test many games / .xes scenes from a JSON manifest:
.\tools\windows\Run-OdinSimWin.ps1 -Manifest '.\scenes.json'
#>
[CmdletBinding()]
param(
    [string]$SimExe = 'E:\xbox360emu-build\XeniOS-source\build\bin\Windows-x86_64\Release\odin_sim_win.exe',
    [string]$GamePath,
    [string]$XesPath,
    [string]$SceneName = 'scene',
    [string]$Manifest,
    [string]$ContentRoot = 'C:\Users\conor\OneDrive\Personal\Documents\xbox360emu\diagnostics-perf-20261214\win-sim-root\files\content',
    [string]$OutputRoot = 'C:\Users\conor\OneDrive\Personal\Documents\xbox360emu\diagnostics-perf-20261214\win-sim-runs',
    [ValidateRange(10, 300)]
    [int]$RunSeconds = 25,
    [double]$GuestCapFps = 30.0,
    [double]$ClockMhz = 680.0,
    [switch]$Pacing,
    [switch]$Headless,
    [string[]]$ExtraArgs
)

$ErrorActionPreference = 'Stop'

if (-not (Test-Path $SimExe)) {
    throw "Simulator binary not found: $SimExe. Run tools\windows\Build-OdinSimWin.ps1 first."
}
$modelScript = Join-Path (Split-Path $PSScriptRoot -Parent) 'android\odin_perf_model.py'
if (-not (Test-Path $modelScript)) {
    throw "Predictor script not found: $modelScript"
}

function Get-Scenes {
    if ($Manifest) {
        $raw = Get-Content -Raw -Path $Manifest | ConvertFrom-Json
        $list = @()
        foreach ($item in $raw) {
            $list += [PSCustomObject]@{
                Name        = if ($item.name) { [string]$item.name } else { [IO.Path]::GetFileNameWithoutExtension($item.game_path) }
                GamePath    = [string]$item.game_path
                XesPath     = if ($item.xes_path) { [string]$item.xes_path } else { $null }
                GuestCapFps = if ($null -ne $item.guest_cap_fps) { [double]$item.guest_cap_fps } else { $GuestCapFps }
                RunSeconds  = if ($item.run_seconds) { [int]$item.run_seconds } else { $RunSeconds }
            }
        }
        return ,$list
    }
    if (-not $GamePath) {
        throw 'Provide either -GamePath or -Manifest.'
    }
    return ,@([PSCustomObject]@{
        Name        = $SceneName
        GamePath    = $GamePath
        XesPath     = $XesPath
        GuestCapFps = $GuestCapFps
        RunSeconds  = $RunSeconds
    })
}

$scenes = Get-Scenes
New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null
$results = @()

foreach ($sc in $scenes) {
    $safeName = ($sc.Name -replace '[^A-Za-z0-9._-]', '_')
    $sceneDir = Join-Path $OutputRoot $safeName
    New-Item -ItemType Directory -Force -Path $sceneDir | Out-Null

    $logFile = Join-Path $sceneDir 'xenia.log'
    $storageDir = Join-Path $sceneDir 'storage'
    $cacheDir = Join-Path $OutputRoot '_shared_cache'
    if (Test-Path $logFile) { Remove-Item -Force $logFile }

    Write-Host ""
    Write-Host "=== WinOdinSim: $($sc.Name) ==="

    $simArgs = @(
        "--sim_target=$($sc.GamePath)",
        "--sim_storage_root=$storageDir",
        "--sim_cache_root=$cacheDir",
        "--sim_auto_exit_seconds=$($sc.RunSeconds)",
        "--sim_odin_profile=true",
        "--odin_sim_pacing=$($Pacing.IsPresent.ToString().ToLower())",
        "--odin_sim_clock_mhz=$ClockMhz",
        "--sim_headless=$($Headless.IsPresent.ToString().ToLower())",
        "--log_file=$logFile"
    )
    if ($ContentRoot -and (Test-Path $ContentRoot)) {
        $simArgs += "--sim_content_root=$ContentRoot"
    }
    if ($sc.XesPath) {
        if (-not (Test-Path $sc.XesPath)) {
            Write-Warning "Skipping $($sc.Name): XesPath not found ($($sc.XesPath))"
            continue
        }
        $simArgs += "--sim_restore_xes=$($sc.XesPath)"
    }
    if ($ExtraArgs) {
        $simArgs += $ExtraArgs
    }

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $proc = Start-Process -FilePath $SimExe -ArgumentList $simArgs -PassThru -NoNewWindow
    $timeoutMs = ($sc.RunSeconds + 90) * 1000
    if (-not $proc.WaitForExit($timeoutMs)) {
        Write-Warning "  Timed out after $($timeoutMs/1000)s; terminating process."
        try { $proc.Kill() } catch {}
    }
    $sw.Stop()
    $exitCode = if ($proc.HasExited) { $proc.ExitCode } else { -1 }

    $predObj = $null
    $stage = 'failed'
    if (Test-Path $logFile) {
        # Score only post-restore steady-state lines when a .xes slot was restored.
        $scoreLog = $logFile
        if ($sc.XesPath) {
            $lines = Get-Content -Path $logFile
            $restoreIdx = -1
            for ($i = 0; $i -lt $lines.Count; $i++) {
                if ($lines[$i] -match 'RestoreFromFile.*success=true') {
                    $restoreIdx = $i
                }
            }
            if ($restoreIdx -ge 0) {
                $postLog = Join-Path $sceneDir 'post_restore.log'
                $lines[($restoreIdx)..($lines.Count - 1)] | Set-Content -Encoding UTF8 $postLog
                $scoreLog = $postLog
                $stage = 'xes_restored'
            } else {
                $stage = 'xes_restore_failed'
            }
        } else {
            $stage = 'ran'
        }

        if ($stage -ne 'xes_restore_failed') {
            $predJson = & python -B $modelScript --log $scoreLog --guest-cap-fps $sc.GuestCapFps --json 2>&1
            if ($LASTEXITCODE -eq 0 -and $predJson) {
                $predJsonText = ($predJson -join "`n")
                $predJsonText | Set-Content -Encoding UTF8 (Join-Path $sceneDir 'prediction.json')
                $predObj = $predJsonText | ConvertFrom-Json
                if ($predObj.ok) {
                    $stage = 'steady_state'
                }
            }
        }
    }

    $row = [PSCustomObject]@{
        Scene               = $sc.Name
        Stage               = $stage
        ExitCode            = $exitCode
        ElapsedSec          = [math]::Round($sw.Elapsed.TotalSeconds, 1)
        WinSwapFps          = if ($predObj -and $predObj.ok) { $predObj.source_swap_fps } else { $null }
        OdinPredGpuMs       = if ($predObj -and $predObj.ok) { $predObj.predicted_gpu_ms_680mhz } else { $null }
        OdinPredFps         = if ($predObj -and $predObj.ok) { $predObj.predicted_fps } else { $null }
        OdinPredUncappedFps = if ($predObj -and $predObj.ok) { $predObj.predicted_uncapped_fps } else { $null }
        GpuHeadroomMs       = if ($predObj -and $predObj.ok) { $predObj.gpu_headroom_ms } else { $null }
        TopBottleneck       = if ($predObj -and $predObj.ok) { "$($predObj.top_bottleneck) ($($predObj.top_bottleneck_share_pct)%)" } else { '' }
        RenderPasses        = if ($predObj -and $predObj.ok) { $predObj.workload_per_swap.render_passes } else { $null }
        Draws               = if ($predObj -and $predObj.ok) { $predObj.workload_per_swap.draws } else { $null }
        Dispatches          = if ($predObj -and $predObj.ok) { $predObj.workload_per_swap.dispatches } else { $null }
        CoarseDraws         = if ($predObj -and $predObj.ok) { $predObj.workload_per_swap.coarse_effective } else { $null }
        LogPath             = $logFile
    }
    $results += $row
    if ($predObj -and $predObj.ok) {
        Write-Host ("  -> Win {0:N1} FPS ({1}s wall) | Odin2 Portal Pred: {2:N2} ms ({3:N1} FPS, uncapped {4:N1}) | Top: {5}" -f `
            $row.WinSwapFps, $row.ElapsedSec, $row.OdinPredGpuMs, $row.OdinPredFps, $row.OdinPredUncappedFps, $row.TopBottleneck)
    } else {
        Write-Host "  -> Stage: $stage (exit=$exitCode, elapsed=$($row.ElapsedSec)s)"
    }
}

$summaryJson = Join-Path $OutputRoot 'summary.json'
$summaryCsv = Join-Path $OutputRoot 'summary.csv'
$results | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 $summaryJson
$results | Export-Csv -NoTypeInformation -Path $summaryCsv

Write-Host ""
Write-Host "=== Native Windows Odin2 Portal Simulator Summary ==="
$results | Format-Table Scene, Stage, ElapsedSec, WinSwapFps, OdinPredGpuMs, OdinPredFps, GpuHeadroomMs, TopBottleneck -AutoSize
Write-Host "Saved summary: $summaryJson"
