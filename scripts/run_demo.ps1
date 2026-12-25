<#
.SYNOPSIS
  One-command ClearToDispatch demo for Windows.
.DESCRIPTION
  Runs scripts\setup.ps1 (venv, backend deps, frontend build if missing/stale, models if
  missing - offline is fine), then starts uvicorn serving the API, WebSocket stream and the
  built dashboard on http://localhost:8000. Ctrl+C stops it.
  Env: PORT, CTD_HOST, CTD_SKIP_SETUP=1, CTD_SKIP_FRONTEND=1, CTD_SKIP_MODELS=1, plus the backend's
  CTD_DB_PATH, CTD_AUTOSTART, CTD_RIDE_CONFIG, CTD_UPLOAD_DIR, CTD_ALLOWED_HOSTS (the server answers
  only Host names localhost/127.0.0.1/[::1] plus this list; see README "Security notes").
  Simulated interlock only. Not a certified safety system.
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\run_demo.ps1
.EXAMPLE
  scripts\run_demo.ps1 -Port 9000 -NoModels
#>
[CmdletBinding()]
param(
    [int]$Port = $(if ($env:PORT) { [int]$env:PORT } else { 8000 }),
    [string]$HostAddress = $(if ($env:CTD_HOST) { $env:CTD_HOST } else { '127.0.0.1' }),
    [switch]$NoModels,
    [switch]$NoFrontend,
    [switch]$ForceBuild,
    [switch]$SkipSetup
)
. (Join-Path $PSScriptRoot '_common.ps1')

if ($env:CTD_SKIP_SETUP -eq '1') { $SkipSetup = $true }
if (-not $SkipSetup) {
    & (Join-Path $PSScriptRoot 'setup.ps1') -NoModels:$NoModels -NoFrontend:$NoFrontend -ForceBuild:$ForceBuild
    if ($LASTEXITCODE -ne 0) { Stop-WithError 'setup failed' }
}
$py = Get-VenvPython
if (-not $py) { Stop-WithError '.venv missing; run scripts\setup.ps1' }

if (-not (Test-Path -LiteralPath (Join-Path $FrontendDir 'dist\index.html'))) {
    Write-Warn "frontend/dist not built: only the API is served (http://localhost:$Port/docs)"
}

$inUse = $false
$tcp = New-Object System.Net.Sockets.TcpClient
try { $tcp.Connect('127.0.0.1', $Port); $inUse = $true } catch { $inUse = $false } finally { $tcp.Close() }
if ($inUse) { Stop-WithError "port $Port is already in use. Stop the other process or use -Port <free port>." }

Write-Host ''
Write-Host " ClearToDispatch demo: http://localhost:$Port" -ForegroundColor Green
Write-Host "   API docs: http://localhost:$Port/docs   (Ctrl+C to stop)"
Write-Host '   Decision-support prototype. Simulated interlock. Not a certified safety system.'
Write-Host ''

Push-Location -LiteralPath $BackendDir
try {
    # --no-proxy-headers: never trust X-Forwarded-For (it would let a client pick its own rate-limit key).
    & $py -m uvicorn app.main:app --host $HostAddress --port $Port --no-proxy-headers --timeout-graceful-shutdown 2
    exit $LASTEXITCODE
} finally { Pop-Location }
