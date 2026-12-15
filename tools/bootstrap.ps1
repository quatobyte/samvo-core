$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $python = '.\.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        if (Test-Path -LiteralPath '.venv') { throw 'Existing .venv is incomplete. Check it first.' }
        python -m venv .venv
        if ($LASTEXITCODE) { throw 'venv failed' }
    }
    & $python -m pip install -c requirements-dev.lock setuptools wheel
    if ($LASTEXITCODE) { throw 'Build tools failed' }
    & $python -m pip install -c requirements-dev.lock --no-build-isolation -e '.[dev]'
    if ($LASTEXITCODE) { throw 'Editable install failed' }
    & "$PSScriptRoot\check.ps1"
} finally {
    Pop-Location
}
