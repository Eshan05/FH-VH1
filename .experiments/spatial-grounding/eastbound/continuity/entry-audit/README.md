# Left eastbound entry check

[The ten missed entries, 28 seconds](missed-entries.mp4) |
[Review and matched IDs](passages.csv) | [Original entry list](../result/entries.csv)

I identified 56 apparent motor-vehicle passages across the left entry on
the 69-second replay, and could find at least one saved track position for
each of those vehicles. Only 46 met the exact entry rule. The other ten
are not ten wholly missing vehicles:

- Seven IDs first appear beyond the line. These range from 0.8 rectified
  pixels past it to more than 300 pixels. This is not a delay estimate:
  the first few pixels can be dominated by centre placement.
- Three IDs appear on both sides, but samples are missing at the crossing.
  IDs 10204 and 431 each skip one image on the sampled clock, 10391 skips
  three. No position is invented for the skipped times.

The 46 counted IDs had 31 uninterrupted histories, 14 that had gaps and
were picked up again without an early termination, and one that both had
gaps and ended early (10368). The end of the clip is not an exit.

## Scope and method

The section is NW-E at rectified x=234, between y=113.31 and y=208.31
([section definition](../../../calibration/east_routes.py)). I inspected
all 347 unlabelled [review images](../inspection/) from 9890 through 11966
in order, with gate ticks, plus a strip through the gate. I noted approximate
crossings and visual cues before comparing to track coordinates. The
[visual log](visual-crossings.csv) has zero-based review sample numbers
(frame 9890 + 6 x sample), approximate heights and subsequent matched IDs.
Do not treat the sample column as an exact crossing time. Matches use
appearance, direction, nearby road users and continuity in the footage,
not same-frame nearest-centre alone. Two of the riders are not assigned
their matched IDs until several seconds after crossing.

I excluded shoulder traffic on or outside the outer stripe, uncertain
edge appearances and vehicles already to the right at the start. The
corner of the view clips part of the shoulder. This is a single-reviewer
visual count, not an exhaustive ground truth for the road, a success rate
for all traffic, or proof of continuous identity. In particular 10353 and
10387 have only seven and four samples respectively under those IDs.

The [entry rule](../../../calibration/east_routes.py) requires the same ID on
two consecutive sampled images straddling the section, both within its
width and moving forward. The [check](../../../calibration/east_runs.py) (`east_entry_check`)
compares the manual matches with this list and prints counts by default.
Run with the project's pybench 3.12 Python from calibration. The optional
--report and --film flags write fresh outputs only. The film shows one
reviewed track at a time over the original camera frames. The green ring
moves between adjacent samples and disappears at gaps. Other vehicles are
not labelled here. No tracker, entry or position data were edited.
