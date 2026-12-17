# Collect an already-running, warmed gameplay scene without changing device data.
[CmdletBinding()]
param(
    [ValidatePattern('^[A-Za-z0-9._:-]+$')]
    [string]$Serial,
    [string]$AdbPath = "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe",
    [ValidatePattern('^[A-Za-z0-9._]+$')]
    [string]$Package = 'jp.xenios.emulator.github.debug',
    [string]$OutputRoot = (Join-Path (Get-Location) 'scratch/android-perf'),
    [ValidateRange(15, 600)]
    [int]$Seconds = 120,
    [string]$LogPath,
    # Uses the game's SurfaceView. Does not require a debuggable APK or logging.
    [switch]$PresentationOnly,
    # Collect the SurfaceView and internal counters in one run.
    [switch]$IncludePresentation,
    [string]$Scene,
    [switch]$SelfTest
)
$ErrorActionPreference = 'Stop'

function Get-PerformanceSummary {
    param([string[]]$Lines, [int]$DiscardSamples = 1)
    $samples = @()
    $sample = $null
    $previousTotal = -1L
    $missingSummaries = 0
    foreach ($line in $Lines) {
        if ($line -match 'SwapSummary dt_ms=(\d+) swaps=(\d+) \(\+(\d+)\) refreshed=\d+ \(\+(\d+)\)') {
            $total = [long]$Matches[2]
            if ($total -lt $previousTotal) { throw 'Guest frame counter reset: benchmark spans a restart.' }
            if ($previousTotal -ge 0 -and ($total - $previousTotal) -ne [long]$Matches[3]) {
                ++$missingSummaries
            }
            $previousTotal = $total
            $sample = [PSCustomObject]@{
                Milliseconds = [long]$Matches[1]
                Swaps = [long]$Matches[3]
                Refreshed = [long]$Matches[4]
                GpuMilliseconds = $null
                Compiling = $false
            }
            if ($line -match 'placeholders=(\d+).*queued=(\d+) busy=(\d+)') {
                $sample.Compiling = ([long]$Matches[1] + [long]$Matches[2] + [long]$Matches[3]) -gt 0
            }
            if ($line -match '\bwarming=([1-9]\d*)') { $sample.Compiling = $true }
            $samples += $sample
        } elseif ($null -ne $sample -and $line -match 'GpuTime per_swap total=([0-9.]+)ms') {
            $sample.GpuMilliseconds = [double]::Parse($Matches[1], [Globalization.CultureInfo]::InvariantCulture)
        }
    }
    # The first interval may start before collection. Drop it, not the whole log buffer.
    $samples = @($samples | Select-Object -Skip $DiscardSamples)
    if (!$samples.Count) { throw 'No complete gameplay summaries. Check halo_android_diagnostics and log_level.' }
    $milliseconds = ($samples | Measure-Object Milliseconds -Sum).Sum
    if ($milliseconds -le 0) { throw 'No elapsed time in gameplay summaries.' }
    $gpuSamples = @($samples | Where-Object { $null -ne $_.GpuMilliseconds -and $_.Swaps -gt 0 })
    $gpuMilliseconds = $null
    if ($gpuSamples.Count) {
        $gpuFrames = ($gpuSamples | Measure-Object Swaps -Sum).Sum
        $gpuTime = ($gpuSamples | ForEach-Object { $_.GpuMilliseconds * $_.Swaps } | Measure-Object -Sum).Sum
        $gpuMilliseconds = [math]::Round($gpuTime / $gpuFrames, 2)
    }
    $swaps = [long]($samples | Measure-Object Swaps -Sum).Sum
    $refreshed = [long]($samples | Measure-Object Refreshed -Sum).Sum
    [PSCustomObject]@{
        Samples = $samples.Count
        CounterGaps = $missingSummaries
        MeasuredMilliseconds = [long]$milliseconds
        MeasuredSeconds = [math]::Round($milliseconds / 1000, 2)
        Swaps = $swaps
        Refreshed = $refreshed
        SwapFps = [math]::Round(1000 * $swaps / $milliseconds, 2)
        RefreshFps = [math]::Round(1000 * $refreshed / $milliseconds, 2)
        GpuMillisecondsPerSwap = $gpuMilliseconds
        SamplesWithCompilation = @($samples | Where-Object Compiling).Count
    }
}

function Get-GameSurface {
    param([string[]]$Lines)
    $layers = @(foreach ($entry in $Lines) {
        $name = $entry.Trim()
        # Android 15 wraps names in layer metadata. --latency still needs
        # the plain name including the numeric layer ID.
        if ($name -match '^RequestedLayerState\{((?:[0-9a-f]+\s+)?SurfaceView.*?#\d+)(?:\s.*)?\}$') {
            $name = $Matches[1]
        }
        if ($name -match '^(?:[0-9a-f]+\s+)?SurfaceView' -and $name.Contains("$Package/")) { $name }
    })
    $blast = @($layers | Where-Object { $_ -match 'BLAST' })
    if ($blast.Count) { $layers = $blast }
    if ($layers.Count -ne 1 -or $layers[0].Contains("'")) {
        throw 'Could not identify a single game SurfaceView. Check that the game is visible and running.'
    }
    return $layers[0]
}

function Add-PresentationSample {
    param([Collections.Generic.List[long]]$Times, [string[]]$Lines)
    # FrameTracker::dumpStats writes desired, actual and ready timestamps
    # in ns. The first read also covers frames from before the test.
    $current = [Collections.Generic.SortedSet[long]]::new()
    foreach ($line in $Lines) {
        if ($line -match '^\s*-?\d+\s+(\d+)\s+-?\d+\s*$') {
            $ns = [long]$Matches[1]
            if ($ns -gt 0 -and $ns -lt [long]::MaxValue) { [void]$current.Add($ns) }
        }
    }
    if (!$current.Count) { throw 'No presentation timestamps available for this SurfaceView. Use diagnostics alone if this device omits them.' }
    if (!$Times.Count) {
        $Times.Add($current.Max)
        return
    }
    $last = $Times[$Times.Count - 1]
    if (!$current.Contains($last)) { throw 'Missing overlap between SurfaceFlinger samples. Try a shorter polling interval.' }
    foreach ($ns in $current) {
        if ($ns -gt $last) { $Times.Add($ns) }
    }
}

function Get-PresentationSummary {
    param([Collections.Generic.List[long]]$Times)
    if ($Times.Count -lt 2) { throw 'The game stopped presenting frames.' }
    $count = $Times.Count - 1
    $elapsed = ($Times[$count] - $Times[0]) / 1e9
    $intervals = [double[]]::new($count)
    for ($i = 0; $i -lt $count; ++$i) {
        $intervals[$i] = ($Times[$i + 1] - $Times[$i]) / 1e6
    }
    [array]::Sort($intervals)
    [PSCustomObject]@{
        PresentedFrames = $count
        MeasuredSeconds = [math]::Round($elapsed, 3)
        PresentedFps = [math]::Round($count / $elapsed, 3)
        MedianFrameMs = [math]::Round($intervals[[math]::Ceiling($count * 0.50) - 1], 3)
        P95FrameMs = [math]::Round($intervals[[math]::Ceiling($count * 0.95) - 1], 3)
        P99FrameMs = [math]::Round($intervals[[math]::Ceiling($count * 0.99) - 1], 3)
    }
}

if ($SelfTest) {
    $surface = "SurfaceView[$Package/jp.xenios.emulator.EmulatorActivity](BLAST)#272"
    $legacy = Get-GameSurface @($surface, "Background for $surface")
    $wrapped = Get-GameSurface @("RequestedLayerState{$surface parentId=271}",
        "RequestedLayerState{Background for $surface parentId=271}",
        "RequestedLayerState{SurfaceView[$Package/Layer]#270 parentId=1 z=-2}")
    if ($legacy -ne $surface -or $wrapped -ne $surface) {
        throw 'Incorrect SurfaceFlinger layer selection.'
    }
    $prefixed = Get-GameSurface @("RequestedLayerState{32d886c $surface parentId=271}",
        "RequestedLayerState{Background for 32d886c $surface parentId=271}")
    if ($prefixed -ne "32d886c $surface") { throw 'Lost the SurfaceView hash prefix.' }
    $duplicateRejected = $false
    try { Get-GameSurface @($surface, ($surface -replace '#272','#273')) | Out-Null }
    catch { $duplicateRejected = $_.Exception.Message -like 'Could not identify*' }
    if (!$duplicateRejected) { throw 'Ambiguous surface was accepted.' }
    $fixture = @(
        'SwapSummary dt_ms=5000 swaps=50 (+50) refreshed=50 (+50) placeholders=0 null=9 queued=0 busy=0 deferred=0 warming=9',
        'GpuTime per_swap total=20.0ms',
        'SwapSummary dt_ms=10000 swaps=250 (+200) refreshed=150 (+100)',
        'GpuTime per_swap total=40.0ms'
    )
    $summary = Get-PerformanceSummary $fixture 0
    if ($summary.SamplesWithCompilation -ne 1) { throw 'Disk cache warmup ignored.' }
    if ($summary.MeasuredMilliseconds -ne 15000 -or $summary.Swaps -ne 250 -or
        $summary.Refreshed -ne 150 -or $summary.CounterGaps) { throw 'Raw sample totals incorrect.' }
    $gap = Get-PerformanceSummary ($fixture + 'SwapSummary dt_ms=5000 swaps=280 (+10) refreshed=180 (+10)') 0
    if ($gap.CounterGaps -ne 1) { throw 'Missing log interval went undetected.' }
    if ($summary.SwapFps -ne 16.67 -or $summary.RefreshFps -ne 10 -or $summary.GpuMillisecondsPerSwap -ne 36) {
        throw 'Weighted timing / refreshed-frame accounting failed.'
    }
    if ((Get-PerformanceSummary $fixture).SwapFps -ne 20) { throw 'Partial first interval was not discarded.' }
    $restartRejected = $false
    try { Get-PerformanceSummary ($fixture + 'SwapSummary dt_ms=5000 swaps=10 (+10) refreshed=10 (+10)') 0 | Out-Null }
    catch { $restartRejected = $_.Exception.Message -like 'Guest frame counter reset:*' }
    if (!$restartRejected) { throw 'Restarted process was accepted as one benchmark.' }
    $times = [Collections.Generic.List[long]]::new()
    Add-PresentationSample $times @('16666666','1 1 1','2 50000000 3','0 0 0','5 9223372036854775807 6')
    Add-PresentationSample $times @('2 50000000 3','3 100000000 4','4 150000000 7')
    Add-PresentationSample $times @('3 100000000 4','4 150000000 7','4 150000000 7','5 250000000 7')
    $present = Get-PresentationSummary $times
    if ($present.PresentedFrames -ne 3 -or $present.PresentedFps -ne 15 -or
        $present.MedianFrameMs -ne 50 -or $present.P95FrameMs -ne 100) {
        throw 'Incorrect presentation timings or duplicate frames.'
    }
    $gapRejected = $false
    try { Add-PresentationSample $times @('1 300000000 3','4 350000000 6') }
    catch { $gapRejected = $_.Exception.Message -like 'Missing overlap*' }
    if (!$gapRejected) { throw 'Lost presentation samples were accepted.' }
    Write-Host 'PASS: weighted FPS, refresh, GPU timing, warmup, restarts, presentation timestamps and gaps.'
    return
}
if ($IncludePresentation -and $PresentationOnly) { throw 'Choose one presentation mode.' }
if ($LogPath -and ($PresentationOnly -or $IncludePresentation)) { throw 'Presentation timing requires a running game.' }
if ($LogPath) {
    Get-PerformanceSummary (Get-Content -LiteralPath $LogPath) | ConvertTo-Json
    return
}
if (!$Serial) { throw 'Specify -Serial for the device to measure.' }
if (!(Test-Path -LiteralPath $AdbPath -PathType Leaf)) { throw "ADB not found: $AdbPath" }
function Invoke-Adb {
    param([string[]]$Arguments)
    # Windows PowerShell treats adb's successful pull progress on stderr as
    # a terminating error under Stop. Use the native exit code for adb.
    $previousPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $result = & $AdbPath -s $Serial @Arguments 2>&1
    } finally {
        $ErrorActionPreference = $previousPreference
    }
    if ($LASTEXITCODE -ne 0) { throw "ADB failed: $($Arguments -join ' ')`n$($result -join "`n")" }
    ($result -join "`n").Trim()
}
function Save-Text {
    param([string]$Name, [string]$Value)
    [IO.File]::WriteAllText((Join-Path $outputDirectory $Name), $Value + "`n", [Text.UTF8Encoding]::new($false))
}
# Record the environment that actually ran the APK. A device's preferred ABI
# can differ from the package ABI when Android's native bridge is in use.
function Get-DeviceInfo {
    $info = [ordered]@{}
    $keys = @('ro.product.manufacturer', 'ro.product.model', 'ro.build.fingerprint',
              'ro.product.cpu.abi', 'ro.dalvik.vm.native.bridge', 'ro.kernel.qemu',
              'ro.boot.qemu', 'ro.hardware.vulkan')
    $properties = $keys | ForEach-Object { "echo $_=`$(getprop $_)" }
    $raw = Invoke-Adb @('shell', ($properties -join '; '))
    foreach ($line in ($raw -split '\r?\n')) {
        if ($line -match '^(ro\.[\w.]+)=(.*)$') { $info[$Matches[1]] = $Matches[2] }
    }
    $info.PageSize = [int](Invoke-Adb @('shell', 'getconf PAGE_SIZE'))
    $appAbi = Invoke-Adb @('shell', "dumpsys package $Package | grep primaryCpuAbi= || true")
    if ($appAbi -match 'primaryCpuAbi=([\w-]+)') { $info.AppAbi = $Matches[1] }
    $info.Display = Invoke-Adb @('shell', 'wm size')
    $info.CompositorGles = Invoke-Adb @('shell', "dumpsys SurfaceFlinger | grep 'GLES:' || true")
    return $info
}

function Measure-Interval {
    param([string]$Layer, [Collections.Generic.List[long]]$Times)
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $nextReading = 5
    while ($true) {
        if (!$PresentationOnly -and $logProcess.HasExited) { throw 'Logcat collector stopped early.' }
        if ($Layer) {
            $sample = Invoke-Adb @('shell', "dumpsys SurfaceFlinger --latency '$Layer'")
            Add-PresentationSample $Times ($sample -split '\r?\n')
            $duration = ($Times[$Times.Count - 1] - $Times[0]) / 1e9
            if ($duration -gt $timer.Elapsed.TotalSeconds + 5) {
                throw 'The first timestamp was stale. Check that the scene is running.'
            }
            if ($timer.Elapsed.TotalSeconds -gt $Seconds + 5 -and $duration -lt $Seconds) {
                throw 'Presentation stopped or the full interval could not be measured.'
            }
        } else {
            $duration = $timer.Elapsed.TotalSeconds
        }
        if (!$PresentationOnly -and $timer.Elapsed.TotalSeconds -ge $nextReading) {
            [PSCustomObject]@{
                Seconds = [math]::Round($timer.Elapsed.TotalSeconds, 1)
                Readings = Invoke-Adb @('shell', 'for f in gpu_busy_percentage gpuclk; do echo $f; cat /sys/class/kgsl/kgsl-3d0/$f 2>/dev/null || true; done')
            }
            Write-Host ("Collecting gameplay {0}/{1}s" -f [int]$timer.Elapsed.TotalSeconds, $Seconds)
            $nextReading += 5
        }
        if ($duration -ge $Seconds) { break }
        if ($Layer) { Start-Sleep -Milliseconds 450 }
        else { Start-Sleep -Seconds 5 }
    }
}
if ((Invoke-Adb @('get-state')) -ne 'device') { throw 'ADB device is not ready.' }
$processIdBefore = Invoke-Adb @('shell', "pidof $Package")
if (!$processIdBefore) { throw 'Start the game and warm the chosen scene before measuring.' }
$outputDirectory = Join-Path $OutputRoot ([DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ') + '-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path $outputDirectory | Out-Null
$environment = Get-DeviceInfo
$metadata = [ordered]@{
    Serial = $Serial
    Package = $Package
    Scene = $Scene
    Device = $environment
    PidBefore = $processIdBefore
    RequestedSeconds = $Seconds
}
$layer = ''
$times = [Collections.Generic.List[long]]::new()
if ($IncludePresentation -or $PresentationOnly) {
    $layer = Get-GameSurface ((Invoke-Adb @('shell', 'dumpsys SurfaceFlinger --list')) -split '\r?\n')
    $metadata.Layer = $layer
}
if ($PresentationOnly) {
    # Best effort. Non-debuggable installs may restrict access to the APK.
    $hashes = Invoke-Adb @('shell', "pm path $Package | cut -d: -f2 | xargs -r sha256sum 2>/dev/null || true")
    $metadata.ApkSha256 = @([regex]::Matches($hashes, '(?m)^[0-9A-Fa-f]{64} ') |
        ForEach-Object { $_.Value.Trim().ToUpperInvariant() })
    $metadata.StartedUtc = [DateTime]::UtcNow.ToString('o')
    Measure-Interval $layer $times
    $metadata.PidAfter = Invoke-Adb @('shell', "pidof $Package")
    if ($metadata.PidAfter -ne $processIdBefore) { throw 'App process changed during the benchmark.' }
    $summary = Get-PresentationSummary $times
    Save-Text 'metadata.json' ($metadata | ConvertTo-Json)
    Save-Text 'present-times-ns.txt' ($times -join "`n")
    Save-Text 'summary.json' ($summary | ConvertTo-Json)
    $summary | Format-List
    Write-Host "Presentation benchmark saved to $outputDirectory"
    return
}
$externalRoot = "/sdcard/Android/data/$Package/files"
# A direct debug launch can precede the launcher's first profile copy.
Save-Text 'internal-profile.txt' (Invoke-Adb @('shell', "run-as $Package sh -c 'if [ -f files/xenios_android_profile.txt ]; then cat files/xenios_android_profile.txt; fi'"))
Save-Text 'saved-config.toml' (Invoke-Adb @('shell', "run-as $Package cat files/xenios.config.toml"))
foreach ($file in @('xenios_android_profile.txt', 'halo_experiment.txt')) {
    Save-Text $file (Invoke-Adb @('shell', "if [ -f '$externalRoot/$file' ]; then cat '$externalRoot/$file'; fi"))
}
Save-Text 'startup-log.txt' (Invoke-Adb @('logcat', "--pid=$processIdBefore", '-d', '-v', 'threadtime', '-s', 'xenia:*'))
$apkPaths = (Invoke-Adb @('shell', "pm path $Package")) -split '\r?\n'
$apkHashes = @()
for ($i = 0; $i -lt $apkPaths.Count; ++$i) {
    $apkFile = Join-Path $outputDirectory "installed-$i.apk"
    Invoke-Adb @('pull', ($apkPaths[$i] -replace '^package:', ''), $apkFile) | Out-Null
    $apkHashes += (Get-FileHash -LiteralPath $apkFile -Algorithm SHA256).Hash
}
$metadata.ApkSha256 = $apkHashes
$metadata.StartedUtc = [DateTime]::UtcNow.ToString('o')
Save-Text 'metadata.json' ($metadata | ConvertTo-Json)
$logFile = Join-Path $outputDirectory 'logcat.txt'
$logProcess = Start-Process -FilePath $AdbPath -WindowStyle Hidden -PassThru `
    -ArgumentList @('-s', $Serial, 'logcat', "--pid=$processIdBefore", '-v', 'threadtime', '-T', '1', 'xenia:V', '*:W') `
    -RedirectStandardOutput $logFile -RedirectStandardError (Join-Path $outputDirectory 'logcat-stderr.txt')
try {
    $gpuSamples = @(Measure-Interval $layer $times)
} finally {
    if (!$logProcess.HasExited) { Stop-Process -Id $logProcess.Id }
}
$metadata.PidAfter = Invoke-Adb @('shell', "pidof $Package")
Save-Text 'metadata.json' ($metadata | ConvertTo-Json)
Save-Text 'gpu-samples.json' ($gpuSamples | ConvertTo-Json)
Save-Text 'meminfo.txt' (Invoke-Adb @('shell', "dumpsys meminfo $Package"))
$screenshot = Start-Process -FilePath $AdbPath -WindowStyle Hidden -PassThru -Wait `
    -ArgumentList @('-s', $Serial, 'exec-out', 'screencap', '-p') `
    -RedirectStandardOutput (Join-Path $outputDirectory 'screen.png') `
    -RedirectStandardError (Join-Path $outputDirectory 'screen-stderr.txt')
if ($screenshot.ExitCode -ne 0) { throw 'Screenshot capture failed.' }
if ($metadata.PidAfter -ne $metadata.PidBefore) { throw 'App process changed during the benchmark.' }
$summary = Get-PerformanceSummary (Get-Content -LiteralPath $logFile)
if ($IncludePresentation) {
    Save-Text 'present-times-ns.txt' ($times -join "`n")
    $summary | Add-Member -NotePropertyName Presentation -NotePropertyValue (Get-PresentationSummary $times)
}
Save-Text 'summary.json' ($summary | ConvertTo-Json)
$summary | Format-List
Write-Host "Benchmark saved to $outputDirectory"
