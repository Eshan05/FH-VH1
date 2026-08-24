# Baner Road road-user audit

Read-only evaluation of L3 approach30 and the experimental rider-flow L4 outputs,
150 sampled frames at stride 6. 3 x 25-frame visual windows starting at 9890,
10190 and 10580. review.mp4 shows L4 centres at left and selected L3 boxes
for active L4 IDs at right. highlights.jpg is a three-frame overview.

Run audit_runs.py frames, audit_runs.py rare, audit_runs.py audit and audit_runs.py video from this folder using the project
pybench 3.12 interpreter. FFmpeg refuses to replace review.mp4. marks.json
records rough visual clicks, not a census: the first and last point use stacked
896x504 images, middle uses 1280x720. checks.csv uses nearest centres, so
do not score this as detector precision or identity truth. In particular the
last red cars are visually ambiguous and the yellow three-wheeler body type
is uncertain. rare.jpg checks the middle observation per predicted rare class
and ID, not every frame. IDs may appear under several classes.

## Findings
- City bus IDs 80, 82, 278: 239 observations in 149 frames, 90 with two
  active IDs. 237 outer-lane rows (88 extra), two queue candidates for one
  bus at frame 10730. No complete bus route for those three IDs.
- Building IDs 177, 245, 265, 313: 156 bus rows. None linked to a road, lane
  or route. Class totals without spatial filtering are unreliable.
- Southbound white minibus is visible in south.jpg throughout the third
  clip. No L3 centre even within 60 pixels of the reviewed trajectory
  at 1280x720. Two of three marked centres lie just outside the ROI;
  check raw tile proposals before attributing the failure to ROI filtering.
- 19 L4 IDs change class. White minibus 121: 42 bus, 14 truck, 57 van,
  SE-W to south. Auto-rickshaw 136: 25 tricycle and 57 car. ID 149:
  105 tricycle, 8 car, 21 van. ID 256 includes bus labels on a red vehicle.
- Parked car 13 and truck 57 have zero speed and no route; yellow truck 35
  has a through path. These are spot checks, not a parked vehicle classifier.
- L4 excludes people and bicycles. Six of seven pedestrian clicks matched
  L3 people; no unambiguous moving bicycle was established. L3 bicycle
  labels are intermittent, with zero recorded speed where valid.
- All 7,881 L4 motorcycle rows lack speed by design. L3 kinematics are not
  interchangeable with repaired IDs. No independent physical speed or
  acceleration truth. L4 has no acceleration or overtaking output; slow
  groups are not confirmed queues. Do not infer unique counts from IDs.
- Next: replay the bus against raw tile proposals and compare duplicate
  suppression with nearby vehicles as negative controls. Then isolate the
  south exit loss and validate class stability before publishing counts.
