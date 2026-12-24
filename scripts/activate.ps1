# Activates the IntentFit .venv and loads workspace-specific .env variables
# into the current PowerShell session so pip, uv, Hugging Face, and temp files
# stay on E: instead of filling C:.
#
# Usage: . .\scripts\activate.ps1

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvActivate = Join-Path $ProjectRoot ".venv\Scripts\Activate.ps1"

if (-not (Test-Path -LiteralPath $VenvActivate)) {
    throw "Virtual environment activation script not found: $VenvActivate"
}

. $VenvActivate

$EnvFile = Join-Path $ProjectRoot ".env"
if (Test-Path -LiteralPath $EnvFile) {
    Get-Content -LiteralPath $EnvFile | ForEach-Object {
        $line = $_.Trim()
        if (-not $line -or $line.StartsWith("#") -or ($line -notmatch "=")) {
            return
        }
        $parts = $line -split "=", 2
        $key = $parts[0].Trim()
        $val = $parts[1].Trim().Trim('"').Trim("'")
        if ($key) {
            $isPathKey = $key.EndsWith("_HOME") -or $key.EndsWith("_CACHE") -or $key.EndsWith("_DIR") -or $key -in @("TMPDIR", "TEMP", "TMP")
            if ($isPathKey -and -not [System.IO.Path]::IsPathRooted($val)) {
                $val = [System.IO.Path]::GetFullPath((Join-Path $ProjectRoot $val))
            }
            Set-Item -Path "Env:$key" -Value $val
            if ($isPathKey) {
                if (-not (Test-Path -LiteralPath $val)) {
                    New-Item -ItemType Directory -Force -Path $val | Out-Null
                }
            }
        }
    }
    Write-Output "IntentFit environment activated with workspace cache paths loaded from .env"
} else {
    Write-Warning ".env not found at $EnvFile; copy .env.example to .env to persist custom paths."
}
