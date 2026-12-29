# Shared helpers for the ClearToDispatch PowerShell scripts. Dot-source it: . "$PSScriptRoot\_common.ps1"
# Works on Windows PowerShell 5.1 and PowerShell 7+, from any cwd, with spaces in the repo path.

$ErrorActionPreference = 'Stop'
$Repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$BackendDir = Join-Path $Repo 'backend'
$FrontendDir = Join-Path $Repo 'frontend'
$VenvDir = Join-Path $Repo '.venv'

function Write-Info([string]$Msg) { Write-Host "==> $Msg" -ForegroundColor Cyan }
function Write-Warn([string]$Msg) { Write-Host "WARN: $Msg" -ForegroundColor Yellow }
function Stop-WithError([string]$Msg) { Write-Host "ERROR: $Msg" -ForegroundColor Red; exit 1 }

function Get-VenvPython {
    foreach ($p in @((Join-Path $VenvDir 'Scripts\python.exe'), (Join-Path $VenvDir 'bin/python'))) {
        if (Test-Path -LiteralPath $p) { return $p }
    }
    return $null
}

# Run a native command; return $true when it exits 0. Arguments are passed as an array (spaces safe).
function Invoke-Native([string]$Exe, [string[]]$Arguments, [switch]$Quiet) {
    # PS 5.1 turns redirected native stderr into terminating errors under 'Stop'; judge by exit code only.
    $ErrorActionPreference = 'Continue'
    try {
        if ($Quiet) { & $Exe @Arguments *> $null } else { & $Exe @Arguments | Out-Host }
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
}

# Every pinned package exists for Python 3.11 to 3.14 and for no other. An older one cannot install them, and neither
# can a newer one: there is no onnxruntime for 3.15 yet, and 3.15 is what the big button on python.org gives.
$PyFits = 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 14) else 1)'
$PyNeed = 'It needs Python 3.11 to 3.14 (3.13 is best; 3.15 is too new). Get 3.13 from python.org/downloads/windows (not the big button, which gives the newest), or set $env:PYTHON.'

function Find-BasePython {
    $check = $PyFits
    $cands = @()
    if ($env:PYTHON) { $cands += , @($env:PYTHON) }
    $cands += , @('py', '-3.13'); $cands += , @('py', '-3.12'); $cands += , @('py', '-3.14'); $cands += , @('py', '-3.11')
    $cands += , @('python'); $cands += , @('python3'); $cands += , @('py', '-3')
    foreach ($c in $cands) {
        $exe = $c[0]; $pre = @($c | Select-Object -Skip 1)
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
        if (Invoke-Native $exe ($pre + @('-c', $check)) -Quiet) { return , $c }
    }
    return $null
}

function Initialize-Venv {
    $py = Get-VenvPython
    if ($py) {
        if (Invoke-Native $py @('-c', $PyFits) -Quiet) { return $py }
        # Made with a Python this project cannot use (3.15, say): nothing installs into it.
        Stop-WithError "The .venv folder here was made with a Python this project cannot use. Delete the .venv folder, then run this again. $PyNeed"
    }
    $base = Find-BasePython
    if (-not $base) { Stop-WithError "No Python here that this project can use. $PyNeed" }
    Write-Info "creating virtualenv in .venv (using: $($base -join ' '))"
    $exe = $base[0]; $pre = @($base | Select-Object -Skip 1)
    if (-not (Invoke-Native $exe ($pre + @('-m', 'venv', $VenvDir)))) { Stop-WithError 'failed to create .venv' }
    $py = Get-VenvPython
    if (-not $py) { Stop-WithError 'venv created but no interpreter found in .venv' }
    if (-not (Invoke-Native $py @('-m', 'pip', 'install', '--upgrade', 'pip') -Quiet)) { Write-Warn 'pip upgrade failed (continuing)' }
    return $py
}

# Ctrl+C in the first seconds of the very first setup leaves a .venv without pip, or with a part of it. Same as
# pip_works and ensure_pip in _common.sh.
function Test-PipWorks([string]$Py) { return (Invoke-Native $Py @('-m', 'pip', 'install', '--help') -Quiet) }
function Confirm-Pip([string]$Py) {
    if (Test-PipWorks $Py) { return }
    Write-Info 'the .venv folder here is only half made (no working pip in it): finishing it'
    $null = Invoke-Native $Py @('-m', 'ensurepip', '--upgrade', '--default-pip') -Quiet
    if (-not (Test-PipWorks $Py)) {
        Stop-WithError 'The .venv folder here is only half made. Delete the .venv folder, then run this again.'
    }
}

# Installs from backend/requirements.lock (exact pins + SHA-256, pip --require-hashes) when the
# venv is Python >= 3.12 (what the lock is resolved for). Python 3.11, or CTD_NO_LOCK=1, falls
# back to the loose requirements.txt with a warning. MediaPipe is not in the lock (see README).
function Install-BackendDeps([string]$Py) {
    $req = Join-Path $BackendDir 'requirements.txt'
    $lock = Join-Path $BackendDir 'requirements.lock'
    $stamp = Join-Path $VenvDir '.ctd-requirements.sha256'
    $useLock = $false
    if ((Test-Path -LiteralPath $lock) -and $env:CTD_NO_LOCK -ne '1') {
        if (Invoke-Native $Py @('-c', 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)') -Quiet) { $useLock = $true }
        else { Write-Warn 'Python < 3.12: requirements.lock does not apply; installing the UNPINNED requirements.txt' }
    } elseif ($env:CTD_NO_LOCK -eq '1') {
        Write-Warn 'CTD_NO_LOCK=1: installing the UNPINNED requirements.txt (no hash checking)'
    }
    if ($useLock) { $want = 'lock:' + (Get-FileHash -LiteralPath $lock -Algorithm SHA256).Hash.ToLower() }
    else { $want = (Get-FileHash -LiteralPath $req -Algorithm SHA256).Hash.ToLower() }
    $have = if (Test-Path -LiteralPath $stamp) { (Get-Content -LiteralPath $stamp -Raw).Trim() } else { '' }
    if ($want -eq $have -and (Invoke-Native $Py @('-c', 'import fastapi, uvicorn, httpx, websockets') -Quiet)) {
        Write-Info 'backend dependencies up to date'; return
    }
    Confirm-Pip $Py
    if ($useLock) {
        Write-Info 'installing backend dependencies (backend/requirements.lock, --require-hashes)'
        if (-not (Invoke-Native $Py @('-m', 'pip', 'install', '--require-hashes', '-r', $lock))) {
            Stop-WithError 'pip install from requirements.lock failed (offline? hash mismatch? see output above; $env:CTD_NO_LOCK=1 uses the loose spec)'
        }
    } else {
        Write-Info 'installing backend dependencies (backend/requirements.txt)'
        if (-not (Invoke-Native $Py @('-m', 'pip', 'install', '-r', $req))) { Stop-WithError 'pip install failed (offline? see output above)' }
    }
    # Same format as the bash scripts write (no trailing newline) so both share the stamp.
    [System.IO.File]::WriteAllText($stamp, $want)
}

function Test-Npm { return [bool](Get-Command npm -ErrorAction SilentlyContinue) }

# The build tool (Vite) runs on Node "^20.19.0 || >=22.12.0"; an older Node installs with warnings and then fails to
# build with an error that names the wrong fix. Same rule as node_version_fits in _common.sh.
$NodeNeed = 'Node 22.12 or newer (nodejs.org)'
$script:NodeTold = $false
function Test-NodeVersionFits([string]$Version) {
    if ($Version -notmatch '^v?(\d+)\.(\d+)') { return $false }
    $major = [int]$Matches[1]; $minor = [int]$Matches[2]
    return (($major -gt 22) -or (($major -eq 22) -and ($minor -ge 12)) -or (($major -eq 20) -and ($minor -ge 19)))
}
# Says once, with the fix, that this Node cannot build the screen.
function Test-NodeReady {
    $have = ''
    try { $have = [string](& node --version) } catch { $have = '' }
    if (Test-NodeVersionFits $have) { return $true }
    if (-not $script:NodeTold) {
        if ($have) { Write-Warn "Node $have is too old to build the screen. It needs $NodeNeed. Install it, then run this again." }
        else { Write-Warn "There is no Node here. The screen needs $NodeNeed. Install it, then run this again." }
    }
    $script:NodeTold = $true
    return $false
}

function Install-FrontendDeps {
    if (-not (Test-Path -LiteralPath (Join-Path $FrontendDir 'package.json'))) { Write-Warn 'frontend/package.json not found; skipping frontend'; return $false }
    if (-not (Test-Npm)) { Write-Warn "npm not found. The screen needs $NodeNeed. Install it, then run this again."; return $false }
    $lock = Join-Path $FrontendDir 'package-lock.json'
    $marker = Join-Path $FrontendDir 'node_modules\.package-lock.json'
    if ((Test-Path -LiteralPath $marker) -and (-not (Test-Path -LiteralPath $lock) -or
            (Get-Item -LiteralPath $lock).LastWriteTimeUtc -le (Get-Item -LiteralPath $marker).LastWriteTimeUtc)) {
        Write-Info 'frontend dependencies up to date'; return $true
    }
    if (-not (Test-NodeReady)) { return $false }
    Write-Info 'installing frontend dependencies'
    Push-Location -LiteralPath $FrontendDir
    try {
        $ok = $false
        if (Test-Path -LiteralPath $lock) { $ok = Invoke-Native 'npm' @('ci', '--no-audit', '--no-fund') }
        if (-not $ok) { $ok = Invoke-Native 'npm' @('install', '--no-audit', '--no-fund') }
        return $ok
    } finally { Pop-Location }
}

function Test-FrontendBuildStale {
    $index = Join-Path $FrontendDir 'dist\index.html'
    if (-not (Test-Path -LiteralPath $index)) { return $true }
    $built = (Get-Item -LiteralPath $index).LastWriteTimeUtc
    foreach ($p in 'src', 'public', 'index.html', 'package.json', 'package-lock.json', 'vite.config.ts', 'tsconfig.json', 'tsconfig.app.json') {
        $full = Join-Path $FrontendDir $p
        if (-not (Test-Path -LiteralPath $full)) { continue }
        $item = Get-Item -LiteralPath $full
        if ($item.PSIsContainer) {
            $newer = Get-ChildItem -LiteralPath $full -Recurse -File -ErrorAction SilentlyContinue |
                Where-Object { $_.LastWriteTimeUtc -gt $built } | Select-Object -First 1
            if ($newer) { return $true }
        } elseif ($item.LastWriteTimeUtc -gt $built) { return $true }
    }
    return $false
}

function Build-Frontend([switch]$Force) {
    if (-not (Test-Path -LiteralPath (Join-Path $FrontendDir 'package.json'))) { return $false }
    if (-not (Test-Npm)) { return $false }
    if (-not $Force -and -not (Test-FrontendBuildStale)) { Write-Info 'frontend build up to date (frontend/dist)'; return $true }
    if (-not (Test-NodeReady)) { return $false }
    Write-Info 'building frontend (npm run build)'
    Push-Location -LiteralPath $FrontendDir
    try { return (Invoke-Native 'npm' @('run', 'build')) } finally { Pop-Location }
}

# Optional MediaPipe pose; same versions and reasons as ensure_pose in _common.sh. Non-fatal.
function Install-Pose([string]$Py) {
    Write-Info 'installing pose (mediapipe==1.5.0)'
    $ok = (Invoke-Native $Py @('-m', 'pip', 'install', '--no-deps', 'mediapipe==1.5.0')) -and
        (Invoke-Native $Py @('-m', 'pip', 'install', 'absl-py==2.5.1', 'flatbuffers==25.12.19', 'matplotlib==3.11.2', 'sounddevice==0.5.6'))
    if ($ok) { Write-Info 'that red ERROR about opencv-contrib-python is expected, ignore it' }
    $ok = $ok -and
        (Invoke-Native $Py @((Join-Path $Repo 'scripts\download_models.py'), '--only', 'pose_landmarker_lite.task'))
    if (-not $ok) { Write-Warn 'pose install failed; the phone check will be weaker' }
}

function Install-Models([string]$Py) {
    Write-Info 'checking CV models (optional; only video mode needs them)'
    if (-not (Invoke-Native $Py @((Join-Path $Repo 'scripts\download_models.py')))) {
        Write-Warn 'model download failed (offline?). Simulator mode works; video mode will report model.health FAULT.'
    }
}
