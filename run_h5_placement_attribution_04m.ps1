$ErrorActionPreference = "Stop"

$python = Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\python.exe"
$runner = Join-Path $PSScriptRoot "h5_placement_attribution_04m.py"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Working Python 3.13 runtime not found at $python"
}

& $python -u $runner @args
exit $LASTEXITCODE
