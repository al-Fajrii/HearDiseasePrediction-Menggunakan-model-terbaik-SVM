# start-dev.ps1 — Menjalankan Backend ML (FastAPI :8000) & Frontend Modern (Next.js :3000)
$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RootDir

# Pilih interpreter Python yang memiliki scikit-learn & fastapi
$PyCandidates = @(
    "C:\Users\Syafiq\AppData\Local\Programs\Python\Python313\python.exe",
    "python"
)
$PythonExe = $null
foreach ($cand in $PyCandidates) {
    if ($cand -eq "python" -or (Test-Path $cand)) {
        try {
            & $cand -c "import fastapi, uvicorn, sklearn" 2>$null
            if ($LASTEXITCODE -eq 0) {
                $PythonExe = $cand
                break
            }
        } catch {}
    }
}

if (-not $PythonExe) {
    Write-Error "Python dengan fastapi, uvicorn, dan scikit-learn tidak ditemukan. Jalankan: pip install -r requirements.txt"
    exit 1
}

Write-Host "Menjalankan CardioCDSS Backend API (FastAPI) di http://127.0.0.1:8000 ..." -ForegroundColor Green
$ApiProc = Start-Process -FilePath $PythonExe -ArgumentList "-m", "uvicorn", "api.main:app", "--reload", "--reload-dir", "api", "--reload-dir", "src", "--host", "127.0.0.1", "--port", "8000" -WorkingDirectory $RootDir -PassThru

try {
    Write-Host "Menjalankan CardioCDSS Web App (Next.js) di http://localhost:3000 ..." -ForegroundColor Cyan
    Set-Location (Join-Path $RootDir "web")
    npm run dev
} finally {
    if ($ApiProc -and -not $ApiProc.HasExited) {
        Write-Host "`nMenghentikan FastAPI Backend..." -ForegroundColor Yellow
        Stop-Process -Id $ApiProc.Id -Force -ErrorAction SilentlyContinue
    }
}
