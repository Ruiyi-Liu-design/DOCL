param([Parameter(ValueFromRemainingArguments=$true)][string[]]$RunnerArgs)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    python -B run_unified_benchmark.py @RunnerArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
