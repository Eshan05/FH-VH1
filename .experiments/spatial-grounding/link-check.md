# Baner Road: opposing carriageways

Run flow_runs.py link_check from FH-VH1 using artifacts/pybench/env-3.12/Scripts/python.exe.
Uses artifacts/l3/approach30/kinematics.csv, the Intersection original and
baner.osm ([OSM API extent](https://api.openstreetmap.org/api/0.6/map?bbox=73.7698,18.5645,73.7734,18.5675);
[OpenStreetMap contributors, ODbL](https://www.openstreetmap.org/copyright)).
Use new output names for a rerun: links.csv is overwritten; links.mp4 is not.

Visual reference: reference.jpg, near 330, 332.4 and 334.8 s. Three vehicles
travel upper-right (westbound); five lower-left (eastbound). Match by starting
box centres to L2 IDs. Only known through traffic, not a blind test. The two
primary one-way OSM ways each say lanes=2; they are not lane boundaries.

Compare nearest of the two carriageways against a direction filter (not an HMM):
use displacement over +/- 5 sampled steps, clipped at endpoints. Require >=1 m,
heading within about 45 degrees of way direction, distance <=12 m, and exactly
one qualifying way. These are exploratory settings, not learned thresholds.
[Newson and Krumm](https://www.microsoft.com/en-us/research/publication/hidden-markov-map-matching-noise-sparseness/)
is a sequence-based alternative when connected routes and turns are considered.

197 valid observations of 200 possible, not 197 independent labels. Nearest:
123 agreed, 74 disagreed. Filter: 170 agreed, 27 unresolved including all 24
valid samples of ID 121. All 170 projected points were north of their matched
centrelines, median separation 8.46 m. This is not surveyed error. Check for
systematic registration bias on stationary road features held out from fitting.
Do not translate points by 8.46 m or infer lanes from the snapped coordinates.
