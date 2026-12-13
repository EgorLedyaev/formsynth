<#
.SYNOPSIS
    Starts FormSynth backend (uvicorn) and frontend (Vite) in isolated local Windows SQLite dev mode.
.DESCRIPTION
    Bootstraps `.local_dev/formsynth_dev.sqlite3`, loads generated local dev credentials,
    sets `COMPUTE_BACKEND=local_cpu` and `CELERY_TASK_ALWAYS_EAGER=true`, and cleanly
    manages both API and Vite dev servers until Ctrl+C.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BackendDir = Join-Path $RepoRoot "backend"
$FrontendDir = Join-Path $RepoRoot "frontend"
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$BootstrapScript = Join-Path $RepoRoot "scripts\bootstrap_local_dev.py"
$CredsPath = Join-Path $RepoRoot ".local_dev\dev_credentials.json"

if (-not (Test-Path $PythonExe)) {
    throw "Python virtualenv not found at '$PythonExe'. Create .venv and install backend dependencies first."
}

Write-Host "Bootstrapping FormSynth local dev environment..." -ForegroundColor Cyan
& $PythonExe $BootstrapScript
if ($LASTEXITCODE -ne 0) {
    throw "bootstrap_local_dev.py exited with code $LASTEXITCODE."
}

if (-not (Test-Path $CredsPath)) {
    throw "Expected local dev credentials file was not created at '$CredsPath'."
}

$creds = Get-Content -Path $CredsPath -Raw -Encoding UTF8 | ConvertFrom-Json

$env:DATABASE_URL = [string]$creds.database_url
$env:STORAGE_DIR = [string]$creds.storage_dir
$env:JWT_SECRET_KEY = [string]$creds.jwt_secret_key
$env:COMPUTE_BACKEND = "local_cpu"
$env:CELERY_TASK_ALWAYS_EAGER = "true"
$env:CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
$env:PYTHONPATH = "$RepoRoot;$BackendDir"

Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host " FormSynth Local Dev Stack" -ForegroundColor Green
Write-Host "------------------------------------------------------------" -ForegroundColor Green
Write-Host " Frontend URL:     http://localhost:5173"
Write-Host " API URL:          http://127.0.0.1:8000"
Write-Host " Demo Login Email: $($creds.email)"
Write-Host " Tenant Slug:      $($creds.tenant_slug)"
Write-Host " Credentials File: $CredsPath"
Write-Host " Press Ctrl+C to stop both services cleanly."
Write-Host "============================================================" -ForegroundColor Green
Write-Host ""

$npmCmd = (Get-Command "npm.cmd" -ErrorAction SilentlyContinue)
if ($null -eq $npmCmd) {
    $npmCmd = (Get-Command "npm" -ErrorAction Stop)
}

$apiProcess = $null
$frontendProcess = $null

try {
    $apiProcess = Start-Process `
        -FilePath $PythonExe `
        -ArgumentList @("-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000") `
        -WorkingDirectory $BackendDir `
        -NoNewWindow `
        -PassThru

    $frontendProcess = Start-Process `
        -FilePath $npmCmd.Source `
        -ArgumentList @("--prefix", $FrontendDir, "run", "dev") `
        -WorkingDirectory $RepoRoot `
        -NoNewWindow `
        -PassThru

    while (-not $apiProcess.HasExited -and -not $frontendProcess.HasExited) {
        Start-Sleep -Milliseconds 500
    }
}
finally {
    Write-Host "`nStopping FormSynth local dev processes..." -ForegroundColor Yellow
    foreach ($proc in @($frontendProcess, $apiProcess)) {
        if ($null -ne $proc -and -not $proc.HasExited) {
            try {
                & taskkill.exe /PID $proc.Id /T /F 2>$null | Out-Null
            }
            catch {
                try {
                    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
                }
                catch {
                    # Ignore already-exited process errors
                }
            }
        }
    }
    Write-Host "FormSynth local dev processes stopped." -ForegroundColor Yellow
}
