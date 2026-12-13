<#
.SYNOPSIS
  CI-style verification for ClearToDispatch (Windows PowerShell 5.1 / PowerShell 7).
.DESCRIPTION
  Runs every gate, keeps going after a failure, prints a summary, exits 1 if any gate failed:
  ruff (backend, eval, scripts), backend pytest, frontend typecheck + test + build,
  eval/run_eval.py, scripts/smoke_test.py (real backend on a free port).
  Env: EVAL_ARGS (extra args for run_eval.py, e.g. "--seeds 1 --no-cv").
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\verify_all.ps1 -SkipEval
#>
[CmdletBinding()]
param([switch]$SkipFrontend, [switch]$SkipEval, [switch]$SkipSmoke, [switch]$NoSetup)
. (Join-Path $PSScriptRoot '_common.ps1')

if (-not $NoSetup) {
    & (Join-Path $PSScriptRoot 'setup.ps1') -NoBuild -NoModels
    if ($LASTEXITCODE -ne 0) { Stop-WithError 'setup failed' }
}
$py = Get-VenvPython
if (-not $py) { Stop-WithError '.venv missing; run scripts\setup.ps1' }

$results = New-Object System.Collections.Generic.List[object]
function Invoke-Gate([string]$Name, [string]$Dir, [string]$Exe, [string[]]$Arguments) {
    Write-Host ''
    Write-Host "==== $Name ====" -ForegroundColor Cyan
    $sw = [Diagnostics.Stopwatch]::StartNew()
    Push-Location -LiteralPath $Dir
    try { $ok = Invoke-Native $Exe $Arguments } finally { Pop-Location }
    $status = if ($ok) { 'PASS' } else { "FAIL (exit $LASTEXITCODE)" }
    $results.Add([pscustomobject]@{ Gate = $Name; Result = $status; Seconds = [int]$sw.Elapsed.TotalSeconds })
}
function Add-Skip([string]$Name, [string]$Why) {
    $results.Add([pscustomobject]@{ Gate = $Name; Result = "SKIP ($Why)"; Seconds = 0 })
}

# backend: its own pyproject; eval + scripts: same rules (backend config, eval as an extra src root).
Invoke-Gate 'ruff backend' $BackendDir $py @('-m', 'ruff', 'check', '.')
$lint = @('-m', 'ruff', 'check', '--config', 'pyproject.toml', '--config', "src = ['.', '../eval']", (Join-Path $Repo 'scripts'))
if (Test-Path -LiteralPath (Join-Path $Repo 'eval')) { $lint += (Join-Path $Repo 'eval') }
Invoke-Gate 'ruff eval+scripts' $BackendDir $py $lint
Invoke-Gate 'backend pytest' $BackendDir $py @('-m', 'pytest', '-q')

if ($SkipFrontend) { Add-Skip 'frontend' '-SkipFrontend' }
elseif (-not (Test-Path -LiteralPath (Join-Path $FrontendDir 'package.json')) -or -not (Test-Npm)) { Add-Skip 'frontend' 'no package.json or npm' }
else {
    [void](Install-FrontendDeps)
    Invoke-Gate 'frontend typecheck' $FrontendDir 'npm' @('run', '--silent', 'typecheck')
    Invoke-Gate 'frontend test' $FrontendDir 'npm' @('test', '--silent')
    Invoke-Gate 'frontend build' $FrontendDir 'npm' @('run', '--silent', 'build')
}

$evalScript = Join-Path $Repo 'eval\run_eval.py'
if ($SkipEval) { Add-Skip 'eval' '-SkipEval' }
elseif (-not (Test-Path -LiteralPath $evalScript)) { Add-Skip 'eval' 'eval/run_eval.py missing' }
else {
    $evalArgs = @($evalScript)
    if ($env:EVAL_ARGS) { $evalArgs += ($env:EVAL_ARGS -split '\s+' | Where-Object { $_ }) }
    Invoke-Gate 'eval' $Repo $py $evalArgs
}

if ($SkipSmoke) { Add-Skip 'smoke test' '-SkipSmoke' }
else { Invoke-Gate 'smoke test' $Repo $py @((Join-Path $Repo 'scripts\smoke_test.py')) }

Write-Host ''
Write-Host '==== summary ====' -ForegroundColor Cyan
$results | Format-Table -AutoSize | Out-Host
if ($results | Where-Object { $_.Result -like 'FAIL*' }) { Write-Host 'VERIFY FAILED' -ForegroundColor Red; exit 1 }
Write-Host 'VERIFY PASSED' -ForegroundColor Green
exit 0
