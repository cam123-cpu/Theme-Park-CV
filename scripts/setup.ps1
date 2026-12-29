<#
.SYNOPSIS
  ClearToDispatch setup (Windows PowerShell 5.1 / PowerShell 7). Idempotent; fast on re-runs.
.DESCRIPTION
  1. create .venv if missing (it needs Python 3.11 to 3.14)
  2. pip install backend/requirements.lock with --require-hashes (Python 3.11 or CTD_NO_LOCK=1:
     loose backend/requirements.txt) when it changed (hash stamp in .venv)
  3. npm ci/install in frontend/ when package-lock.json changed
  4. npm run build when frontend/dist is missing or older than the sources
  5. download CV models if missing (non-fatal; the app runs without them)
  -WithPose also installs MediaPipe pose (finds hands; the phone check needs it).
  Env: PYTHON (base interpreter), CTD_SKIP_FRONTEND=1, CTD_SKIP_MODELS=1, CTD_NO_LOCK=1.
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -NoModels
#>
[CmdletBinding()]
param(
    [switch]$NoFrontend,
    [switch]$NoBuild,
    [switch]$NoModels,
    [switch]$ForceBuild,
    [switch]$WithPose
)
. (Join-Path $PSScriptRoot '_common.ps1')

if ($env:CTD_SKIP_FRONTEND -eq '1') { $NoFrontend = $true }
if ($env:CTD_SKIP_MODELS -eq '1') { $NoModels = $true }

$py = Initialize-Venv
Install-BackendDeps $py
if (-not $NoFrontend) {
    $depsOk = Install-FrontendDeps
    if (-not $depsOk) { Write-Warn 'frontend dependencies not installed; the dashboard will be unavailable' }
    elseif (-not $NoBuild) {
        if (-not (Build-Frontend -Force:$ForceBuild)) { Write-Warn 'frontend build failed; the API still works (dashboard unavailable)' }
    }
}
if (-not $NoModels) { Install-Models $py }
if ($WithPose) { Install-Pose $py }
Write-Info 'setup complete'
exit 0
