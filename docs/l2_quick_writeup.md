# L2: Object-Level Insight

## Objective

Level 2 extends the persistent road-user IDs from Level 1 with coarse object
class, supported vehicle colour, and per-object speed and acceleration in real
units. The focus was reliable evidence from the supplied 4K drone footage rather
than attempting attributes that the pixels cannot support.

## Selected Pipeline

`EDNet-M detection -> FastTrack identity -> Geo-trax stabilization -> DJI camera projection -> smoothed kinematics`

**EDNet-M with VisDrone weights** remains the detector. It was selected because
it is trained for small aerial road users and distinguishes people, motorcycles,
cars, vans, trucks, and buses more reliably than the generic COCO detector tested
in Level 1. The 4K frame is processed as overlapping 1280-pixel tiles so small
motorcycles are not lost by shrinking the whole image.

**FastTrack** preserves the Level 1 identities. It produced fewer duplicate and
fragmented tracks than ByteTrack in the local comparison while retaining almost
the same observations. Class voting across a track also suppresses frame-to-frame
label flicker.

**Geo-trax Stabilo** is used only for frame-to-reference homographies on the
Intersection view. It removes residual drone motion before metric projection,
but does not replace EDNet boxes, classes, or IDs. This keeps the validated Level
1 output unchanged while improving acceleration stability.

**DJI subtitle telemetry** supplies the physical camera model: approximately
70.5 m relative altitude, 24 mm focal length interpreted as 35 mm equivalent,
digital zoom 1.0, GPS, and gimbal yaw, pitch, and roll. Each object's bottom-center
ground-contact point becomes a camera ray intersected with a locally flat road
plane. Metric positions are median-filtered and Savitzky-Golay smoothed before
velocity and signed acceleration are calculated.

**Track-level colour** uses the largest, sharpest full-resolution vehicle crops.
Multiple crops vote on the result, and the system reports unknown when foliage,
shadow, occlusion, or limited visible pixels make a colour unreliable.

## Why Not the Alternatives?

- **SAHI:** reduced throughput from about 2.9 FPS to 0.3 FPS and added questionable
  boxes. Native overlapping tiling retained the useful small-object behavior.
- **SAM:** masks did not improve coarse class, colour, or kinematic evidence and
  were a poor fit for the 4 GB GPU.
- **Generic YOLO:** was weaker on small aerial motorcycles and road-user taxonomy.
- **Geo-trax detector:** covers only four vehicle classes, so only its stabilization
  component is used.
- **Licence-plate OCR:** top-down characters occupy too few source pixels for an
  evidence-based reading.

## Results

The Intersection run contains 224 kinematic tracks and 13,649 valid observations.
Of 57 tracks lasting at least 100 observations, 47 resolve as stationary. The
representative walking median is 3.09 km/h, the moving-vehicle median is 13.97
km/h, and the median vehicle-track p95 acceleration is 0.81 m/s^2.

The Geo-trax regression gate preserved all 14,022 Level 1 observations, 224 IDs,
boxes, classes, confidences, and validity decisions. The moving-track median speed
change was 0.00 km/h and the median absolute change was 0.19 km/h. Acceleration
noise improved on 76 tracks and worsened on 32.

The Multi Road run retains the telemetry-only projection because the oblique view
did not receive a separately validated Geo-trax stabilization pass. It contains
452 kinematic tracks and 26,108 valid observations.

As a geospatial sanity check, 7,973 Intersection vehicle observations lie a median
4.58 m from OpenStreetMap primary or tertiary road centerlines, with 84.0% within
15 m. This supports overall alignment, but is not treated as surveyed speed or
curb-width ground truth.

## Evidence and Limitations

The clean 30-second Intersection video highlights 24 stable tracks, including six
motorcycles, while thin boxes retain visibility of additional persistent road
users. Separate all-label diagnostics cover the Intersection and Multi Road views.

The reported kinematics are geometry-derived estimates. Accuracy depends on the
24 mm focal-length interpretation, relative altitude being close to height above
the road, a locally flat road plane, correct bottom-center ground points, and the
remaining Level 1 tracking quality. Implausible projections are flagged, colour
can abstain, and no surveyed or plate-reading claim is made.
