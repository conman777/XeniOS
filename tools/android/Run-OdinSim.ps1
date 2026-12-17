<#
.SYNOPSIS
Run one or more Xbox 360 games or cross-architecture .xes diagnostic save states
on a PC Android Emulator (AVD) configured as an Odin2 Portal mirror, and predict
real AYN Odin2 Portal (Adreno 740 @ 680 MHz) frame times, FPS, and bottlenecks.

.EXAMPLE
# Single Halo: Reach heavy scene restored directly from an Odin2 Portal .xes slot:
.\tools\android\Run-OdinSim.ps1 -Serial emulator-5580 `
    -GamePath '/sdcard/Android/data/jp.xenios.emulator.github.debug/files/games/halo_reach.iso' `
    -XesPath 'C:\path\to\gameplay_hud.xes' -SceneName 'reach-gameplay_hud'

.EXAMPLE
# Bulk test many games / .xes scenes from a JSON manifest:
.\tools\android\Run-OdinSim.ps1 -Serial emulator-5580 -Manifest '.\scenes.json'
#>
[CmdletBinding()]
param(
    [ValidatePattern('^[A-Za-z0-9._:-]+$')]
    [string]$Serial,
    [string]$AdbPath = "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe",
    [string]$Package = 'jp.xenios.emulator.github.debug',
    [string]$GamePath,
    [string]$XesPath,
    [string]$SceneName = 'scene',
    [string]$Manifest,
    [string]$ProfilePath = (Join-Path $PSScriptRoot 'odin2_portal_sim_profile.txt'),
    [string]$HaloExperimentPath,
    [string]$OutputRoot = (Join-Path (Get-Location) 'scratch\odin-sim'),
    [ValidateRange(2, 60)]
    [int]$SampleIntervals = 6,
    [ValidateRange(15, 300)]
    [int]$BootTimeoutSeconds = 90,
    [ValidateRange(30, 300)]
    [int]$SampleTimeoutSeconds = 150,
    [ValidateRange(15, 120)]
    [int]$StallTimeoutSeconds = 35,
    [ValidateRange(0, 3)]
    [int]$MaxRetries = 1,
    [double]$GuestCapFps = 30.0,
    [switch]$SkipProfilePush
)

function Invoke-Adb {
    param([string[]]$Args)
    $out = & $AdbPath -s $Serial @Args 2>&1
    return ,$out
}

function Resolve-EmulatorSerial {
    if ($Serial) { return $Serial }
    $lines = & $AdbPath devices | Where-Object { $_ -match '^emulator-\d+\s+device' }
    if ($lines.Count -ge 1) {
        return ($lines[0] -split '\s+')[0]
    }
    throw 'No running Android Emulator (emulator-*) found. Start an AVD or pass -Serial.'
}

function Get-Scenes {
    if ($Manifest) {
        $raw = Get-Content -Raw -Path $Manifest | ConvertFrom-Json
        $list = @()
        foreach ($item in $raw) {
            $list += [PSCustomObject]@{
                Name         = if ($item.name) { [string]$item.name } else { [IO.Path]::GetFileNameWithoutExtension($item.game_path) }
                GamePath     = [string]$item.game_path
                XesPath      = if ($item.xes_path) { [string]$item.xes_path } else { $null }
                GuestCapFps  = if ($null -ne $item.guest_cap_fps) { [double]$item.guest_cap_fps } else { $GuestCapFps }
                Intervals    = if ($item.sample_intervals) { [int]$item.sample_intervals } else { $SampleIntervals }
            }
        }
        return ,$list
    }
    if (-not $GamePath) {
        throw 'Provide either -GamePath (for one scene) or -Manifest (for bulk runs).'
    }
    return ,@([PSCustomObject]@{
        Name        = $SceneName
        GamePath    = $GamePath
        XesPath     = $XesPath
        GuestCapFps = $GuestCapFps
        Intervals   = $SampleIntervals
    })
}

$Serial = Resolve-EmulatorSerial
$scenes = Get-Scenes
$ext = "/sdcard/Android/data/$Package/files"
$modelScript = Join-Path $PSScriptRoot 'odin_perf_model.py'
if (-not (Test-Path $modelScript)) {
    throw "Missing predictor script: $modelScript"
}

New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null

# Push Odin2 Portal mirror profile so render-pass structure, memory budgets,
# coarse-shading eligibility, and Qualcomm float-control behavior match the handheld.
if (-not $SkipProfilePush -and (Test-Path $ProfilePath)) {
    Write-Host "Pushing Odin2 Portal mirror profile -> $Serial"
    & $AdbPath -s $Serial push $ProfilePath "$ext/xenios_android_profile.txt" | Out-Null
    if ($HaloExperimentPath -and (Test-Path $HaloExperimentPath)) {
        & $AdbPath -s $Serial push $HaloExperimentPath "$ext/halo_experiment.txt" | Out-Null
    }
}

$results = @()

foreach ($sc in $scenes) {
    $safeName = ($sc.Name -replace '[^A-Za-z0-9._-]', '_')
    $sceneDir = Join-Path $OutputRoot $safeName
    New-Item -ItemType Directory -Force -Path $sceneDir | Out-Null

    Write-Host ""
    Write-Host "=== OdinSim: $($sc.Name) ==="

    $usedXes = $false
    if ($sc.XesPath) {
        if (-not (Test-Path $sc.XesPath)) {
            Write-Warning "Skipping $($sc.Name): XesPath not found ($($sc.XesPath))"
            continue
        }
        & $AdbPath -s $Serial shell "rm -f $ext/diagnostic_save/sim_active.xes; mkdir -p $ext/diagnostic_save" | Out-Null
        Write-Host "  Pushing .xes slot: $(Split-Path -Leaf $sc.XesPath)"
        & $AdbPath -s $Serial push $sc.XesPath "$ext/diagnostic_save/sim_active.xes" | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Failed to push .xes for $($sc.Name) (check AVD free space on /data)."
            continue
        }
        $usedXes = $true
    }

    $logFile = Join-Path $sceneDir 'measure.log'
    $screenFile = Join-Path $sceneDir 'screen.png'
    $predObj = $null
    $stage = 'booting'
    $restoreResult = ''

    for ($attempt = 0; $attempt -le $MaxRetries; $attempt++) {
        if ($attempt -gt 0) {
            Write-Host "  Retrying $($sc.Name) (attempt $($attempt + 1)/$($MaxRetries + 1))..."
        }
        & $AdbPath -s $Serial shell "am force-stop $Package; rm -f $ext/android_state_cmd.txt $ext/android_state_result.txt" | Out-Null
        & $AdbPath -s $Serial logcat -c
        & $AdbPath -s $Serial shell "am start -n $Package/jp.xenios.emulator.EmulatorActivity --es target '$($sc.GamePath)'" | Out-Null

        $booted = $false
        $stage = 'booting'
        $bootChecks = [math]::Ceiling($BootTimeoutSeconds / 2)
        for ($i = 0; $i -lt $bootChecks; $i++) {
            Start-Sleep -Seconds 2
            $appPidRaw = & $AdbPath -s $Serial shell "pidof $Package 2>/dev/null"
            $appPid = if ($appPidRaw) { ($appPidRaw -join '').Trim() } else { '' }
            if (-not $appPid -and $i -ge 3) {
                $stage = 'crashed_on_boot'
                break
            }
            $log = & $AdbPath -s $Serial logcat -d -s xenia:I
            $swaps = @($log | Select-String 'SwapSummary')
            if ($swaps.Count -ge 2) {
                $booted = $true
                $stage = 'first_frames'
                Write-Host "  Title rendering ($($swaps.Count) swap summaries at $($i*2)s)"
                break
            }
        }

        $restoreResult = ''
        if ($booted -and $usedXes) {
            & $AdbPath -s $Serial shell "printf 'restore %s/diagnostic_save/sim_active.xes\n' '$ext' > $ext/android_state_cmd.txt" | Out-Null
            for ($i = 0; $i -lt 30; $i++) {
                Start-Sleep -Seconds 1
                $resRaw = & $AdbPath -s $Serial shell "cat $ext/android_state_result.txt 2>/dev/null"
                $restoreResult = if ($resRaw) { ($resRaw -join "`n").Trim() } else { '' }
                if ($restoreResult) { break }
            }
            if ($restoreResult -like 'ok*') {
                $stage = 'xes_restored'
                Write-Host "  Cross-arch .xes restore: $restoreResult"
            } else {
                $stage = 'xes_restore_failed'
                Write-Warning "  .xes restore failed: '$restoreResult'"
                $booted = $false
            }
        }

        $predObj = $null
        if ($booted) {
            Start-Sleep -Seconds 4
            & $AdbPath -s $Serial logcat -c
            $sampleChecks = [math]::Ceiling($SampleTimeoutSeconds / 3)
            $stallChecks = [math]::Ceiling($StallTimeoutSeconds / 3)
            for ($i = 0; $i -lt $sampleChecks; $i++) {
                Start-Sleep -Seconds 3
                $appPidRaw = & $AdbPath -s $Serial shell "pidof $Package 2>/dev/null"
                $appPid = if ($appPidRaw) { ($appPidRaw -join '').Trim() } else { '' }
                if (-not $appPid) {
                    $stage = 'crashed_during_capture'
                    break
                }
                $dump = & $AdbPath -s $Serial logcat -d -s xenia:I
                $allSums = @($dump | Select-String 'SwapSummary')
                $good = @($allSums | Where-Object { $_ -match 'placeholders=0 .* queued=0 busy=0' })
                $cats = @($dump | Select-String 'GpuCat per_swap')
                if ($good.Count -ge $sc.Intervals -and $cats.Count -ge $sc.Intervals) {
                    $stage = 'steady_state'
                    break
                }
                if ($i -ge $stallChecks -and $allSums.Count -eq 0) {
                    $stage = 'stalled_no_swaps'
                    Write-Warning "  No swaps after $($StallTimeoutSeconds)s; marking stalled."
                    break
                }
            }
            & $AdbPath -s $Serial logcat -d -s xenia:I | Set-Content -Encoding UTF8 $logFile
            & $AdbPath -s $Serial shell 'screencap -p /data/local/tmp/odinsim_snap.png' | Out-Null
            & $AdbPath -s $Serial pull /data/local/tmp/odinsim_snap.png $screenFile | Out-Null

            if ($stage -eq 'steady_state') {
                $predJson = & python -B $modelScript --log $logFile --guest-cap-fps $sc.GuestCapFps --json
                if ($LASTEXITCODE -eq 0 -and $predJson) {
                    $predJson | Set-Content -Encoding UTF8 (Join-Path $sceneDir 'prediction.json')
                    $predObj = $predJson | ConvertFrom-Json
                }
                break
            }
        } else {
            & $AdbPath -s $Serial logcat -d -s xenia:I XeniOS:I | Set-Content -Encoding UTF8 $logFile
        }
    }

    & $AdbPath -s $Serial shell "am force-stop $Package; rm -f /data/local/tmp/odinsim_snap.png $ext/diagnostic_save/sim_active.xes" | Out-Null

    $row = [PSCustomObject]@{
        Scene                 = $sc.Name
        Stage                 = $stage
        RestoreResult         = $restoreResult
        AvdSwapFps            = if ($predObj -and $predObj.ok) { $predObj.source_swap_fps } else { $null }
        OdinPredGpuMs680      = if ($predObj -and $predObj.ok) { $predObj.predicted_gpu_ms_680mhz } else { $null }
        OdinPredFps           = if ($predObj -and $predObj.ok) { $predObj.predicted_fps } else { $null }
        OdinPredUncappedFps   = if ($predObj -and $predObj.ok) { $predObj.predicted_uncapped_fps } else { $null }
        GpuHeadroomMs         = if ($predObj -and $predObj.ok) { $predObj.gpu_headroom_ms } else { $null }
        TopBottleneck         = if ($predObj -and $predObj.ok) { "$($predObj.top_bottleneck) ($($predObj.top_bottleneck_share_pct)%)" } else { '' }
        RenderPasses          = if ($predObj -and $predObj.ok) { $predObj.workload_per_swap.render_passes } else { $null }
        Draws                 = if ($predObj -and $predObj.ok) { $predObj.workload_per_swap.draws } else { $null }
        Dispatches            = if ($predObj -and $predObj.ok) { $predObj.workload_per_swap.dispatches } else { $null }
        CoarseEffective       = if ($predObj -and $predObj.ok) { $predObj.workload_per_swap.coarse_effective } else { $null }
        LogPath               = $logFile
    }
    $results += $row
    if ($predObj -and $predObj.ok) {
        Write-Host ("  -> AVD {0:N1} FPS | Odin2 Portal Pred: {1:N1} ms ({2:N1} FPS, uncapped {3:N1} FPS) | Top: {4}" -f `
            $row.AvdSwapFps, $row.OdinPredGpuMs680, $row.OdinPredFps, $row.OdinPredUncappedFps, $row.TopBottleneck)
    } else {
        Write-Host "  -> Stage: $stage (no steady-state counters captured)"
    }
}

$summaryJson = Join-Path $OutputRoot 'summary.json'
$summaryCsv = Join-Path $OutputRoot 'summary.csv'
$results | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 $summaryJson
$results | Export-Csv -NoTypeInformation -Path $summaryCsv

Write-Host ""
Write-Host "=== Odin2 Portal Simulator Bulk Summary ==="
$results | Format-Table Scene, Stage, AvdSwapFps, OdinPredGpuMs680, OdinPredFps, GpuHeadroomMs, TopBottleneck -AutoSize
Write-Host "Saved summary: $summaryJson"
