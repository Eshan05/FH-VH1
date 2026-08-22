$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$submissionRoot = Join-Path $repoRoot "artifacts\submission\l2"
$packageRoot = Join-Path $submissionRoot "code_package"
$projectRoot = Join-Path $packageRoot "video-intelligence"
$archivePath = Join-Path $submissionRoot "video-intelligence-l2-code.zip"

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

foreach ($directory in @("configs", "scripts", "tests", "video_intelligence")) {
    Copy-Item -LiteralPath (Join-Path $repoRoot $directory) -Destination $projectRoot -Recurse
}

$docsDestination = Join-Path $projectRoot "docs"
New-Item -ItemType Directory -Force -Path $docsDestination | Out-Null
Copy-Item -LiteralPath (Join-Path $repoRoot "docs\l2_writeup.md") -Destination $docsDestination
Copy-Item -LiteralPath (Join-Path $repoRoot "docs\l2_writeup.pdf") -Destination $docsDestination

$sampleDestination = Join-Path $projectRoot "sample_outputs\intersection_30s"
New-Item -ItemType Directory -Force -Path $sampleDestination | Out-Null
foreach ($relativePath in @(
    "artifacts\l2\intersection_30s_stabilized\kinematics_summary.json",
    "artifacts\l2\intersection_30s_stabilized\kinematic_track_summaries.csv",
    "artifacts\l2\geotrax_intersection_30s\Intersection_Merged_vid_transf.txt",
    "artifacts\l2\geotrax_intersection_30s\Intersection_Merged.yaml",
    "artifacts\l2\intersection_30s\attributes\track_attributes.csv"
)) {
    Copy-Item -LiteralPath (Join-Path $repoRoot $relativePath) -Destination $sampleDestination
}

$osmDestination = Join-Path $projectRoot "sample_outputs\osm"
New-Item -ItemType Directory -Force -Path $osmDestination | Out-Null
foreach ($relativePath in @(
    "artifacts\l2\osm\radha_chowk.osm.json",
    "artifacts\l2\osm\context\roads.geojson",
    "artifacts\l2\osm\context\traffic_points.geojson",
    "artifacts\l2\osm\context\summary.json",
    "artifacts\l2\osm\context\intersection_alignment.json"
)) {
    Copy-Item -LiteralPath (Join-Path $repoRoot $relativePath) -Destination $osmDestination
}

$ednetSource = Join-Path $repoRoot ".experiments\EDNet"
$ednetDestination = Join-Path $projectRoot ".experiments\EDNet"
$weightsDestination = Join-Path $ednetDestination "pretrained"
New-Item -ItemType Directory -Force -Path $weightsDestination | Out-Null
Copy-Item -LiteralPath (Join-Path $ednetSource "ednet") -Destination $ednetDestination -Recurse
Copy-Item -LiteralPath (Join-Path $ednetSource "LICENSE") -Destination $ednetDestination
Copy-Item -LiteralPath (Join-Path $ednetSource "README.md") -Destination $ednetDestination
Copy-Item -LiteralPath (Join-Path $ednetSource "requirements.txt") -Destination $ednetDestination
Copy-Item -LiteralPath (Join-Path $ednetSource "pretrained\medium.pt") -Destination $weightsDestination

$geoTraxSource = Join-Path $repoRoot ".experiments\GeoTrax"
$geoTraxDestination = Join-Path $projectRoot ".experiments\GeoTrax"
New-Item -ItemType Directory -Force -Path $geoTraxDestination | Out-Null
foreach ($file in @("geotrax_hbb_yolov8s_1920_v1.pt", "LICENSE", "MODEL_CARD.md")) {
    Copy-Item -LiteralPath (Join-Path $geoTraxSource $file) -Destination $geoTraxDestination
}

Get-ChildItem -LiteralPath $projectRoot -Directory -Recurse -Force |
    Where-Object { $_.Name -eq "__pycache__" } |
    Remove-Item -Recurse -Force

Compress-Archive -LiteralPath $projectRoot -DestinationPath $archivePath -CompressionLevel Optimal

$archive = Get-Item -LiteralPath $archivePath
$sizeMb = [math]::Round($archive.Length / 1MB, 2)
if ($archive.Length -ge 150MB) {
    throw "Archive exceeds the 150 MB limit: $sizeMb MB"
}

Write-Output "Archive: $($archive.FullName)"
Write-Output "Size: $sizeMb MB"
