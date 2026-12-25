<#
.SYNOPSIS
  Bench demo in one command: sets everything up (pose included), then runs scripts\bench.py.
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\run_bench.ps1 --camera 1
#>
. (Join-Path $PSScriptRoot '_common.ps1')
if ($env:CTD_SKIP_SETUP -ne '1') {
    & (Join-Path $PSScriptRoot 'setup.ps1') -WithPose
    if ($LASTEXITCODE -ne 0) { Stop-WithError 'setup failed' }
}
$py = Get-VenvPython
if (-not $py) { Stop-WithError '.venv missing; run scripts\setup.ps1' }
& $py (Join-Path $PSScriptRoot 'bench.py') @args
exit $LASTEXITCODE
