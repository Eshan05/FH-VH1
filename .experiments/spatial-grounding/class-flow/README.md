# Offline track classification experiment

Run from .experiments/spatial-grounding with the pybench 3.12 interpreter:
class_runs.py class_views, class_runs.py class_hold Intersection, class_runs.py class_hold Multi_Road,
flow_runs.py flow_video --classes, class_runs.py class_eval, flow_runs.py verify_flow --classes, class_runs.py class_video.
Existing bus-flow and L3 inputs required. FFmpeg refuses overwrites.

The original L1 labels are already cumulative confidence votes. class_raw is
that historical output, not independent detector logits. track_classes.py
uses sustained evidence and a median box diagonal relative to up to 12
stable car tracks nearby in image height. This is not metric vehicle length.
Only mixed IDs are considered. Decisions are offline; no new detections,
identity merges or gap filling. Unresolved tracks remain eligible for queue
analysis when every candidate is eligible. Stable-but-wrong tracks, such as
building detections, are not fixed by this pass.

Baner: 19 changing IDs, 44 changes. 8 resolved, 11 deferred. Reviewed the
five crops per ID in views.jpg; 14 clear enough for a provisional reference,
including minibus as bus and SUV as car. On these development labels,
majority of historical labels: 6 correct, 8 incorrect. New rule: 8 correct,
6 deferred. No accuracy claim on the five visually ambiguous IDs.
The two 120s replay samples have only five clear additional references;
the rule returned one correct and deferred four. Generalisation unproven.
Class-only output preserved IDs, geometry, route and motion rows. Recomputed
slow-group membership changed for IDs 314 and 317; these are candidates,
not confirmed queues. Review decisions.csv, tracks.csv and *-audit.csv.
