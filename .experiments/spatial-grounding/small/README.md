# Motorcycle replay

Run from .experiments/spatial-grounding with the pybench 3.12 environment:
small_replay.py (cached TensorRT crops), small_check.py (scale comparison),
small_control.py (local FastTrack control), small_link.py (motion links and video;
FFmpeg refuses to overwrite). Two 25-frame sequences at stride 6. Positions are
original image pixels. Manual points come from margin-flow/positions.csv.

All five known unmatched points had original-scale motorcycle detections >0.15.
The local FastTrack replay missed all five at radius 13 in the 1280-wide review
frame. Motion links recovered all five. This is a selected failure set, not recall.
The control uses all classes on the local tile, no global merge or ROI, a fresh
tracker per window and black padding above the saved crop. The video left shows
the original full run, not that control. The right shows separate experimental
IDs. No kinematics or lane labels are transferred. No point interpolation.
Check unseen clips and crossings before integration; a three-frame decision
uses future evidence and can split tracks on missed detections.
