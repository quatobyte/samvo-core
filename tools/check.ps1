$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $python = '.\.venv\Scripts\python.exe'
    & $python -m pip check
    if ($LASTEXITCODE) { throw 'pip check failed' }
    & $python -m ruff check .
    if ($LASTEXITCODE) { throw 'ruff check failed' }
    & $python -m ruff format --check .
    if ($LASTEXITCODE) { throw 'ruff format check failed' }
    & $python -m pytest -q
    if ($LASTEXITCODE) { throw 'pytest failed' }
} finally {
    Pop-Location
}
