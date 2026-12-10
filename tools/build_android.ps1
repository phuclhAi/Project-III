param([string]$CocoAssets, [switch]$Offline)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$env:ANDROID_HOME = Join-Path $projectRoot '.tools\android-sdk'
$env:ANDROID_USER_HOME = Join-Path $projectRoot '.tools\android-user'
$env:GRADLE_USER_HOME = Join-Path $projectRoot '.tools\gradle-home'
$gradle = Join-Path $projectRoot '.tools\gradle-8.10.2\bin\gradle.bat'
$options = @('--no-daemon', '--console=plain')
if ($Offline) { $options += '--offline' }
$apk = 'app\build\outputs\apk\debug\app-debug.apk'
$destination = Join-Path $projectRoot 'artifacts\ir-lab-debug.apk'
if ($CocoAssets) {
    $assetPath = (Resolve-Path -LiteralPath $CocoAssets).Path
    if (!(Test-Path -LiteralPath (Join-Path $assetPath 'yolact\examples.json') -PathType Leaf)) {
        throw 'Prepare the COCO assets with tools/prepare_yolact_android.py first.'
    }
    $options += "-PcocoBenchmarkAssets=$assetPath"
    $apk = Join-Path (Split-Path -Parent $assetPath) 'android-build\outputs\apk\debug\app-debug.apk'
    $destination = Join-Path $projectRoot 'artifacts\ir-lab-coco-debug.apk'
}
Push-Location (Join-Path $projectRoot 'android')
try {
    # Windows PowerShell 5 maps native stderr to ErrorRecord. Preserve those
    # messages as text and use Gradle's actual exit code for build success.
    $ErrorActionPreference = 'Continue'
    & $gradle @options assembleDebug lintDebug 2>&1 | ForEach-Object { $_.ToString() }
    $gradleExitCode = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($gradleExitCode -ne 0) { throw "Android build/check failed: exit $gradleExitCode" }
    New-Item -ItemType Directory -Force (Split-Path -Parent $destination) | Out-Null
    Copy-Item -LiteralPath $apk -Destination $destination -Force
} finally { Pop-Location }
exit 0
