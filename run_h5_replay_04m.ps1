$ErrorActionPreference = "Stop"

$python = Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\python.exe"
$script = Join-Path $PSScriptRoot "h5_replay_attribution_trial_04m.py"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Python 3.13 with torch and mujoco was not found at: $python"
}

& $python -u $script @args
exit $LASTEXITCODE
