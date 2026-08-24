# Large-bus trial and south exit probe

Use the pybench 3.12 interpreter from .experiments/spatial-grounding.
Commands: flow_runs.py flow_video --bus, flow_runs.py verify_flow --bus, vehicle_runs.py bus_eval, vehicle_runs.py bus_video.
Requires the rider-flow inputs and outputs plus existing tracking/merge replays.
FFmpeg refuses overwrite. bus.mp4 shows first/last 5s, original at left.

Offline large-bus-only consolidation after geometry fitting. Persistent
intersection over smaller box, aligned displacement and no conflicting overlaps
are required. Recompute L2 speeds on the union and smooth direction cues, not
raw positions. merged.csv lists original IDs. For one city bus 239 observations
become 149, one for each previously observed frame. 237 outer-lane rows become
149. No interpolation. Bus slow-group candidate rows changed from 14 to 24,
including removal of one duplicate membership. Four other candidate flags
changed. No claim of queue accuracy. 34 routes unchanged. No changes to other
track outputs except those flags. All 197 reference checks use frame-specific
ID aliases. Additional saved replays matched no pairs on Intersection120 or
Multi_Road120. Not a general solution to duplicate IDs or stationary artifacts.

vehicle_runs.py south_probe requires TensorRT. It collects proposals near the manually
reviewed minibus over 25 sampled frames in the 2048,880 tile. vehicle_runs.py south_replay
compares L1 ROI filtering and FastTrack on only those proposals, not full-scene
tracking. Original ROI rejects all 31 proposals. Trial extension admits one
continuous track. This tightly scoped test cannot measure false positives
outside the old boundary. No ROI change applied to production or L4 outputs.
