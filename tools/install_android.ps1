param([string]$Serial, [switch]$SmokeTest, [string]$Model)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$adb = Join-Path $projectRoot '.tools\android-sdk\platform-tools\adb.exe'
$env:ANDROID_USER_HOME = Join-Path $projectRoot '.tools\android-user'
if (-not (Test-Path -LiteralPath $adb)) { throw 'Run Android SDK setup first.' }
$adbArgs = @()
if ($Serial) { $adbArgs = @('-s', $Serial) }
& $adb devices -l
$devices = @(& $adb devices | Where-Object { $_ -match '\sdevice$' })
if (-not $Serial -and $devices.Count -ne 1) { throw 'Pass -Serial to select one ADB transport; a Wi-Fi phone may have both IP and mDNS entries.' }
$apk = Join-Path $projectRoot 'artifacts\ir-lab-debug.apk'
if (-not (Test-Path -LiteralPath $apk)) { throw 'Build artifacts/ir-lab-debug.apk first.' }
& $adb @adbArgs install -r $apk
if ($LASTEXITCODE -ne 0) { throw 'APK installation failed.' }
$launchArgs = @('shell', 'am', 'start', '-n', 'vn.edu.ir.lab/.MainActivity')
if ($SmokeTest) {
    # Clear this app's process for a repeatable launch, without deleting its data.
    & $adb @adbArgs shell am force-stop vn.edu.ir.lab
    $launchArgs += @('--ez', 'smoke_test', 'true')
    if ($Model) { $launchArgs += @('--es', 'model', $Model) }
}
& $adb @adbArgs @launchArgs
if ($LASTEXITCODE -ne 0) { throw 'App launch failed.' }
Write-Output 'Read results on the phone, or run adb logcat -s IRLab:I.'
