# Configure this local clone to use the versioned workspace Git hooks in .githooks/.
# Usage: .\scripts\install_hooks.ps1

git config core.hooksPath .githooks
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
Write-Output "Installed workspace Git hooks (core.hooksPath = .githooks)."
Write-Output "Pre-commit hook enforces bulk-commit review at >= 600 changed lines or >= 20 files."
