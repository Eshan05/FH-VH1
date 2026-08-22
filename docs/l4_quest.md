# L4: Spatial Grounding (100 points)

Source: FlytBase Visual Intelligence Hackathon, 22 August 2026. The Quest,
Level 4, in the participant portal at fbhackathonplatform-production.up.railway.app.
Recovered from the original local Codex session 01a027ff-d980-71a1-8ab3-dd994c49425b,
second turn, captured browser accessibility tree. Level 4 was marked locked.
This is the visible organizer brief, not a detailed judging breakdown.

> The footage carries SRT telemetry — GPS position, altitude, gimbal orientation, per-frame timestamps. Use it to recover the ground-plane projection. Then bind every trajectory to the road network itself: correct link, correct approach, correct direction, correct lane, moment to moment. Output should be map-native. Per-lane metrics on real geometry. Desire lines over the actual road layout. Queue extents drawn along the carriageway.

## Interpretation for FH-VH1

- Reuse the SRT projection from L2. A GPS trace alone does not cover L4.
- Associate each trajectory over time with road link, approach, direction and
  lane, including transitions. Flag unresolved assignments rather than silently
  forcing a lane.
- Display lane metrics, movement desire lines and queue extents on real road
  geometry. Image-space lane counts and straight-line pixel distances alone
  do not meet the map requirement.
- The visible brief specifies no map vendor, surveyed ground-control requirement,
  accuracy threshold or allocation of points within L4.
