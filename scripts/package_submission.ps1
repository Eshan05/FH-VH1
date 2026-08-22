$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$submissionRoot = Join-Path $repoRoot "artifacts\submission\l1"
$packageRoot = Join-Path $submissionRoot "code_package"
$projectRoot = Join-Path $packageRoot "video-intelligence"
$archivePath = Join-Path $submissionRoot "video-intelligence-l1-code.zip"

if (Test-Path $archivePath) {
    throw "Archive already exists: $archivePath"
}

New-Item -ItemType Directory -Force -Path $projectRoot | Out-Null

$projectFiles = @(
    ".gitignore",
    ".python-version",
    "README.md",
    "main.py",
    "pyproject.toml",
    "uv.lock"
)
foreach ($relativePath in $projectFiles) {
    Copy-Item -LiteralPath (Join-Path $repoRoot $relativePath) -Destination $projectRoot
}

foreach ($directory in @("configs", "scripts", "video_intelligence")) {
    Copy-Item -LiteralPath (Join-Path $repoRoot $directory) -Destination $projectRoot -Recurse
}

$docsDestination = Join-Path $projectRoot "docs"
New-Item -ItemType Directory -Force -Path $docsDestination | Out-Null
Copy-Item -LiteralPath (Join-Path $repoRoot "docs\l1_writeup.md") -Destination $docsDestination

$ednetSource = Join-Path $repoRoot ".experiments\EDNet"
$ednetDestination = Join-Path $projectRoot ".experiments\EDNet"
$weightsDestination = Join-Path $ednetDestination "pretrained"
New-Item -ItemType Directory -Force -Path $weightsDestination | Out-Null
Copy-Item -LiteralPath (Join-Path $ednetSource "ednet") -Destination $ednetDestination -Recurse
Copy-Item -LiteralPath (Join-Path $ednetSource "LICENSE") -Destination $ednetDestination
Copy-Item -LiteralPath (Join-Path $ednetSource "README.md") -Destination $ednetDestination
Copy-Item -LiteralPath (Join-Path $ednetSource "requirements.txt") -Destination $ednetDestination
Copy-Item -LiteralPath (Join-Path $ednetSource "pretrained\medium.pt") -Destination $weightsDestination

Get-ChildItem -LiteralPath $projectRoot -Directory -Recurse -Force |
    Where-Object { $_.Name -eq "__pycache__" } |
    Remove-Item -Recurse -Force

Compress-Archive -LiteralPath $projectRoot -DestinationPath $archivePath -CompressionLevel Optimal

$archive = Get-Item -LiteralPath $archivePath
$sizeMb = [math]::Round($archive.Length / 1MB, 2)
if ($archive.Length -ge 200MB) {
    throw "Archive exceeds the 200 MB limit: $sizeMb MB"
}

Write-Output "Archive: $($archive.FullName)"
Write-Output "Size: $sizeMb MB"
