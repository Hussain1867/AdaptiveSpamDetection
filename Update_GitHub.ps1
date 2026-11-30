Set-Location $PSScriptRoot

git status --short

$confirm = Read-Host "Review the changes above. Continue? (yes/no)"
if ($confirm -ne "yes") {
    return
}

$message = Read-Host "Describe today's development work"
if ([string]::IsNullOrWhiteSpace($message)) {
    return
}

git add -A
if ($LASTEXITCODE -ne 0) { return }

git diff --cached --stat

$approve = Read-Host "Commit and upload these files? (yes/no)"
if ($approve -ne "yes") {
    return
}

git diff --cached --quiet
if ($LASTEXITCODE -eq 1) {
    git commit -m "$message"
    if ($LASTEXITCODE -ne 0) { return }
}

git push
if ($LASTEXITCODE -eq 0) {
    Write-Host "GitHub updated successfully." -ForegroundColor Green
} else {
    Write-Host "Upload failed. Check the error." -ForegroundColor Red
}
