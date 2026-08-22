# Tracking experiments

Local experiments only. No production tracker selection depends on these files.

- **sort/**: Start with windows.mp4 and windows.json (four five-second targets).
  compare.mp4 and aligned/compare.mp4 are the shorter default and matched-threshold
  comparisons. Run the SORT scripts from sort/ using the Python interpreter in
  artifacts/pybench/env-3.12/Scripts under the project root. cases.py reads the
  original videos and merge/ frame metadata. bench.py replays cached detections;
  --aligned selects the 0.35 comparison. Existing sequence JSONs are skipped.
  labels.py and window_score.py contain the manual target references.
- **merge/**: Detector snapshots, merge replay and before/after clips.
- **visual/**: Frame-level inspection of the original FastTrack results.
- **gap-audit/**: One-frame interpolation experiment on L3 approach30.

Run merge, visual and gap-audit scripts from the FH-VH1 root. Inputs live under
artifacts/{originals,pybench,l3}. Some scripts write fixed output names and
FFmpeg refuses overwrites; use fresh output paths for new runs. These local
artifacts and installed dependencies are ignored by Git.
