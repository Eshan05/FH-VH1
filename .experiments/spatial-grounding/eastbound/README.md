# Baner Road | Left side, eastbound

**Follow-up:** [Eastbound continuity and measured slow traffic](continuity/README.md)
keeps this replay as its baseline. For the newer 46-entry results, see
the [20-second comparison](continuity/result/highlights.mp4), not the
original 47-ID film below.

The upper carriageway in the rectified picture goes left to right toward the
junction (NW-E). It was measured. The old display selected completed crossings,
which hid **every** upstream observation in its half-minute clip. This is not
the lower westbound return carriageway.

- [Same 30 seconds, previous IDs and all approach observations](approach.mp4)
- [All 47 left-line entry IDs, followed across the available road](entries.mp4)
- [One trip from section to section](follow-169.mp4) and [the missing sample](follow-169-10802.jpg)
- [Where 14 IDs stop before the junction](early.jpg). Each right crop is
  the same area two sample intervals later; the circle is a centre, not a box.

## What the previous view missed

In the [frozen sample](../approach-flow/positions.csv), frames 9890 to 10784,
150 sampled times, NW-E has 4,705 positions from 101 tracker IDs (24 to 37 per
sample). [Run boundaries](runs.csv) split the data into 135 sequences on this
carriageway. This includes stopped traffic, uncertain class assignments and
positions without a painted lane (only 2,728 have a lane). An ID is not
necessarily one distinct vehicle.

The earlier [junction selection](../junction-flow/transitions.csv) included 14
of these IDs: 8 through and 6 left. Of 4,705 positions, 354 belong to the
continuous crossing pieces, 126 are on other pieces of the same 14 IDs, and
4,225 are on the other 87 IDs. The top comparison strip shows all positions
of those 14 IDs, not only the time between the gates.

In the outer half of the measured approach (rectified x = 234 to 869.5),
there are **2,018 positions from 58 IDs, with observations on all 150 samples**.
None was on any of the 14 selected IDs. [Coverage](coverage.csv) counts by
region overlap in IDs. See [all samples](observations.csv) and [separate
geographic traces](approach.geojson); no lines bridge a sample missing on NW-E.

## Starting at the left, not at the junction

From frame 9890 to the last available sample (11966), a single tracker session
processed 347 images at 30000 / (1001 x 6) Hz. This extends the same clip, not
an independent evaluation. The [raw prefix check](prefix.csv) reproduced all
21,184 original frame-ID-class updates within 0.0071 pixel of their rounded
raw centres. Registration: at least 2,109 inliers and at most 0.398 px residual.
The extended rider layer uses the same previously tested association method;
do not assume its internal ID numbers are portable between runs.

[Sections](sections.csv) are the outermost covered probes of NW-E and SE-E,
at x = 234 and 2837, not the image boundaries or physical stop lines. A crossing
requires a forward pair of adjacent observations on the measured pavement
straddling the section. We start each [entry](entrants.csv) at the earlier
sample of its first pair. The [replay](entries.mp4) begins there for the
earliest qualifying ID. This excludes vehicles already downstream. It follows
each ID without requiring any particular destination: [6,349 positions](entrant-points.csv),
[81 separate pieces](entrants.geojson). Thirty IDs have no intervening gap;
the other 17 have 43 missed samples in total. No filled positions in this layer.

| Outcome by ID, not unique vehicles | IDs |
| --- | ---: |
| Also crossed the far eastbound section | 1 |
| Qualified side-road turn | 4 |
| Qualified return to NW-W | 1 |
| Still present at the end, no qualified exit | 27 |
| Last seen before the near end of NW-E, before cutoff | 14 |

One side turn also appears on the last frame. Eleven early endings are
motorcycle IDs, two are cars and one a tricycle. An end of an ID is not an
observed vehicle disappearance. For instance [587 and 599](coincident.csv)
overlap on a white vehicle for eight consecutive samples (under 0.87 px apart);
the cached detector gave the same box car and van hypotheses every time.
Both crossed the left line. No ID was removed or merged for this report.

The independent [strict movement count](movements.csv) from NW-E is 22 through,
13 side and 3 return, including vehicles first seen after the left reference.
None of those 22 through pieces covers both outer lines without interruption.
These are [junction-qualified pieces](movements.geojson), not a denominator
for the 47 entries; a numbered track can have several pieces.

## One traceable trip, not a general continuity claim

[Track 169](candidates.csv) is the only ID with qualifying observations at both
outer lines. The blue car has 140 consecutive NW-E samples in the old window
starting at 9950, after an earlier gap before the section. The original clip
ends while the car is still on the approach. The extended run has 209 of the
210 samples from 9956 to 11210 inclusive. Its two pieces stop at 10796 and
restart at 10808 under the same ID. The missed sample at 10802 occurs at
28.23 seconds in [this replay](follow-169.mp4).

The previous [gap check](../junction-flow/README.md) found a real box on the
missed source image at both crop scales. Forward and reverse features agreed
to 0.128 rectified pixel (not a location-error measurement). The stronger
proposal scored 0.834 and the nearest competing centre was over 109 px away.
The nearest same-family swapped successor disagreed by 110.86 px and failed.
See [results](gap-check/results.csv), [proposals](gap-check/proposals.csv)
and the [pre-replay visual notes](../calibration/east_protocol.md).

The added position is yellow in the close replay. It comes from the detector,
not interpolation. With this separate evidence, the unchanged gate and section
tests both pass. [Evidence CSV](evidence.csv) includes six extra context points;
filter in_sections for the video. [GeoJSON](evidence.geojson) keeps the extra
point distinct from the two original lines. This does not change the raw tracks,
the frozen junction events or the open questions about identity and recall.

## Local procedure

Run in [calibration](../calibration/) with the existing environment and original
offline assets. Each invocation uses the prefix
`rtk proxy ../../../artifacts/pybench/env-3.12/Scripts/python.exe -u`.
The expensive collection has already run. Do not rerun over existing outputs.

1. Original approach: `east_routes.py east_approach`, then `east_routes.py east_video`.
2. Single-session extension: `east_routes.py east_replay collect`, then in a fresh process
   `east_routes.py east_replay project`. The detector cache and alignments are in [continuous](continuous/).
3. `east_routes.py east_span`, `east_routes.py east_extent`, `east_routes.py east_entries --tables`, `east_routes.py east_entries`,
   `east_runs.py east_review`.
4. Secondary diagnostic, in order: `east_routes.py east_gap inspect`, `east_routes.py east_gap detect`,
   `east_routes.py east_gap score`, `east_routes.py east_evidence`, `east_runs.py east_follow`.
5. Read-only checks: `-m unittest check_traffic check_elevation`.

These are local offline experiments on one camera. No production tracking,
calibration, data-set or release changes.
