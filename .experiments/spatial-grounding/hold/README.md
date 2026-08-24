# Frozen motorcycle association test

From .experiments/spatial-grounding run hold_runs.py hold_frames, hold_runs.py hold_eval and
hold_runs.py hold_video using the pybench 3.12 interpreter. Video refuses overwrite.
Uses local L1 ownership replay of cached EDNet tiles from tracking/merge,
first 25 stride-six samples at 120s in each video. Both methods use these
detections. FastTrack uses the usual all-class settings with blank images
(no appearance model); motion_rule.py uses motorcycle detections only and
future evidence, with matching rules copied unchanged from small_runs.py small_link.

marks.json was selected visually before running either method on this test.
Points are in 1920-wide images relative to (700,385) or (800,715); sampled
indices 0,6,12,18,24. Null means not scored. Hungarian one-to-one matching,
radius 13 px at Intersection, 7 at Multi_Road. Audit ID 0 = no match.

Intersection: 16 vs 39 of 39, all nine motion-linked riders retained a single
distinct ID at marked points. Multi_Road: 0 vs 7 of 8, both motion-linked
riders fragmented (5->18 and 12->16). Selected marks only, not full-frame
precision, unseen false positives, all-frame identity or lane accuracy.
No production changes. Treat both windows as development data from now on.
