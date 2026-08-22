# Run from FH-VH1. Use a fresh output path so existing replays stay intact.
param([string]$Root = "artifacts/l3/verified")
$ErrorActionPreference = "Stop"
function Invoke-Checked {
    & rtk @args
    if ($LASTEXITCODE) { throw "Replay failed: $args" }
}
if (Test-Path -LiteralPath $Root) { throw "Choose an unused -Root path" }
New-Item -ItemType Directory -Path $Root | Out-Null
$video = "artifacts/originals/Intersection_Merged.MP4"
$python = @("uv","run","--no-project","--with","pandas","--with","scipy","--with","opencv-python","python","-m")
Invoke-Checked pnpm dlx typescript@7 -p dashboard/l3
Invoke-Checked ffmpeg -v error -n -i $video -map 0:s:0 "$Root/intersection.srt"
foreach ($start in 120,330) {
    $d = "$Root/pulse$start"
    $tracks = "artifacts/pybench/trtIntersection120/tracks.csv"
    $extra = @()
    if ($start -eq 330) {
        $tracks = "artifacts/pybench/reuse/Intersection330-full/tracks.csv"
        $extra = @("--stabilization-transforms","dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt")
    }
    Invoke-Checked @python video_intelligence.l2 $tracks "$Root/intersection.srt" --output-dir $d @extra
    Invoke-Checked @python video_intelligence.l3 $video "$d/kinematics.csv" --output "$d/raw.mp4"
    Invoke-Checked ffmpeg -v error -n -i "$d/raw.mp4" "-c:v" libx264 -preset veryfast -crf 16 -pix_fmt yuv420p -movflags +faststart "$d/pulse.mp4"
    Invoke-Checked @python video_intelligence.l3_dashboard --analysis "$d/l3_analysis.json" "$d/reference.jpg" --video "$d/pulse.mp4" --output-dir "$d/dashboard"
}
Invoke-Checked ffmpeg -v error -n -i "$Root/pulse120/pulse.mp4" -i "$Root/pulse330/pulse.mp4" -filter_complex "[0:v][1:v]concat=n=2:v=1:a=0" "-c:v" libx264 -preset veryfast -crf 17 -movflags +faststart "$Root/intersection-pulse.mp4"
