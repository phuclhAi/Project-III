$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$env:ANDROID_HOME = Join-Path $projectRoot '.tools\android-sdk'
$env:ANDROID_USER_HOME = Join-Path $projectRoot '.tools\android-user'
$env:GRADLE_USER_HOME = Join-Path $projectRoot '.tools\gradle-home'
$gradle = Join-Path $projectRoot '.tools\gradle-8.10.2\bin\gradle.bat'
Push-Location (Join-Path $projectRoot 'android')
try {
    # Windows PowerShell 5 maps native stderr to ErrorRecord. Preserve those
    # messages as text and use Gradle's actual exit code for build success.
    $ErrorActionPreference = 'Continue'
    & $gradle --no-daemon --console=plain assembleDebug lintDebug 2>&1 | ForEach-Object { $_.ToString() }
    $gradleExitCode = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($gradleExitCode -ne 0) { throw "Android build/check failed: exit $gradleExitCode" }
    Copy-Item -LiteralPath 'app\build\outputs\apk\debug\app-debug.apk' -Destination (Join-Path $projectRoot 'artifacts\ir-lab-debug.apk') -Force
} finally { Pop-Location }
exit 0
