# Baner Road elevation and map transfer

**Working road elevation: approximately 570 m above mean sea level.** No surveyed road level or flight log was found. This is not a measurement of drone clearance. Use the [30 s replay](road-replay.mp4) and [experimental GeoJSON](road-fit.geojson) for geometry inspection, not for speed or queue certification. No production settings were changed.

## Road elevation

The junction is the midpoint of OSM nodes [1194045144](https://www.openstreetmap.org/node/1194045144) and [1194045150](https://www.openstreetmap.org/node/1194045150) at 18.5660218 N, 73.7714241 E. These are intersections of the two one-way carriageways with the crossing road, not the drone position. The 64 stations include the junction, both sides of the divided road at approximately 30 m spacing up to the distant bend and beyond, and five branch nodes. These samples are correlated. A DEM cell can include buildings or trees.

| Product | Reference surface | Crossing (m) | Geoid undulation N (m) | Implied AGL if SRT is ellipsoidal (m) |
|---|---|---:|---:|---:|
| Copernicus GLO-30 | EGM2008 | 569.35 | -71.75 | 109.67 |
| FABDEM 1.2 | EGM2008 | 569.75 | -71.75 | 109.27 |
| SRTM 30 m | EGM96 | 571 | -72.10 | 108.36 |
| ASTER 30 m | EGM96 | 562 | -72.10 | 117.36 |

FABDEM removes buildings and trees from Copernicus; it is not an independent vote. ASTER is discordant and varies from 561 to 576 m within the local +/-90 m road sample area including the branch. It is retained as a sensitivity case. Copernicus surface elevations near the two crossing nodes differ by only 0.25 m, not evidence of that precision. Decimal places support recalculation only. GLO-30 rises roughly 14 m toward the west over 660 m on the first carriageway; the junction is not the altitude of the whole Multi Road view.

- Use h = H + N to convert road elevation H to ellipsoid height h. At the crossing this gives 497.60 m for Copernicus. Camera clearance = camera ellipsoid height minus road ellipsoid height. [NOAA height explanation](https://geodesy.noaa.gov/PUBS_LIB/gislis96.html); [NGA grids via PROJ](https://github.com/OSGeo/PROJ-data/blob/master/us_nga/us_nga_README.txt).
- SRT absolute minus relative is 536.801-536.802 m in 11,971 Intersection and 9,140 Multi Road records. The two fields therefore do not independently validate the takeoff location. Raw frame 9890 has 607.263 and 70.462 m; smoothed reference is 70.463 plus median offset = 607.264 m. An ellipsoidal interpretation implies takeoff about 39 m above junction level, **not** proof of a particular rooftop. A direct MSL subtraction gives only 37.9 m and performs poorly. [DJI flight altitude](https://developer.dji.com/onboard-sdk/documentation/guides/component-guide-altitude.html) distinguishes reference types but does not establish the SRT datum or RTK status for these merged files.

## What the images support

The original [98 m experiment](height.md) duplicated SE and missed NW because the link feature order was SE-E, NW-E, SE-W, NW-W. The corrected code groups by arm, checks direction copies match, and tests reversed order. The transfer fit also removes one off-image NW sample. With nominal 2560 px focal length, 29 NW and 30 SE visible divider samples give a 91.83 m effective height at fixed GPS and gimbal pose. NW alone gives 86.13 m, SE 98.00 m, the short side approach 109.94 m. Their disagreement rules out a precision height claim.

The upper-right of Intersection overlaps the lower part of Multi Road despite the large rotation. Assuming a nearly fixed optical centre and shared centred square-pixel intrinsics, prewarp using telemetry, find mutual SIFT matches, use an affine RANSAC consensus, and refine a rotation and one focal length. [Rotation homographies](https://visionbook.mit.edu/homography.html) relate rays, not metric scale. Four frame pairs (0/0, 120/120, 240/240, 330/0 seconds, relative to each video) give 2627-2652 px. Median errors of 0.99-1.19 px on held-out image bands are **within the selected match consensus** in the overlap, not global accuracy. Shared locations and time samples are not independent. Using the 330/0 pair (271 matches, f=2626.53 px) avoids extrapolating yaw drift between reference times. Building-edge gravity estimates varied and included false verticals; they did not override SRT pitch.

## Second view

[Comparison video](elevation.mp4) | [Scores](transfer_results.csv) | [Every check](transfer_points.csv) | [Sensitivity](transfer_sensitivity.csv)

The main fit estimates an effective height **before** XY and yaw adjustment, using only traffic-derived main dividers against paired OSM ways. For each candidate separately, align the map with a rigid translation and heading at Intersection using both arms and the short branch. Transfer the same adjustment to the second view using the relative optics, the recorded GPS delta, and the same Copernicus road height profile relative to the crossing. The Multi Road divider points never enter the optimizer. No vehicle-size or satellite controls are used to fit height. A fitted height can absorb remaining pose and road-model errors.

| Assumption | Straight, 6 points | Bend, 4 points | Beyond bend, 4 points |
|---|---:|---:|---:|
| Relative 70.46 m | 10.3 px | 80.9 px | 34.2 px |
| Terrain 109.67 m | 18.7 px | 76.5 px | 59.4 px* |
| Both arms 91.72 m | 15.9 px | 13.0 px | 33.5 px |

Numbers are median nearest image distances in original 3840x2160 pixels, not metres. Manual marks in multi_check.csv and multi_far_check.csv refer to frame zero. The curve is sampled at 1 px row spacing midway between projected carriageways. *Two far rows lie beyond the terrain model's projected road coverage; nearest endpoints are included, not extrapolated. Horizontal-only differences are recorded separately and exaggerate offsets at sharp curves. Video stabilizes the following 11 s to frame zero for inspection; it does not multiply the sample count.

The two-arm bend result remains 12.7-15.1 px with SRTM or FABDEM relief, but goes to 36.9 px using flat ground. Simulated uniform +/-10 px mark perturbations (500 trials) give 8.5-19.0 px at the 5th-95th percentiles for the main fit. This checks placement sensitivity only. The terrain hypothesis better matches the assumed car box (1.05x vs 1.26x); the original height wins on the straight. No single method is verified for absolute speed. A surveyed length spanning the bend, or a takeoff elevation tied to a confirmed flight altitude reference, would discriminate the hypotheses without tuning to these checks.

## L4 artifacts

The experimental replay uses the both-arm model, with XY offset (-4.86, +0.35) m and +2.55 degrees yaw fitted here, not a default for other scenes. It transforms the existing stabilized centres, never snaps them. 17,505 samples from 354 track IDs and 377 paths become 467 lines and 13 isolated points, splitting at gaps. It retains only geometry, frame spans and track metadata; prior speed and queue metrics are not copied. Reprojection from GeoJSON through the inverse fitted matrix and frame stabilizer differs from input centres by at most 0.026 px. This validates serialization, not the world coordinates.

All three aligned hypotheses agree with the old eight manually checked through vehicles on all 197 samples. This does not resolve scale. The 8,123 corridor tags derive from the same traffic as the map fit, so agreement with them is only an internal check. Unresolved IDs, false detections and parked tracks remain visible. No new detection, identity merge, or lane claim.

## Local rerun

From this directory, use ../../../artifacts/pybench/env-3.12/Scripts/python.exe (tested Python 3.12.13, OpenCV 5.0.0, NumPy 2.5.2, pandas 3.0.5, SciPy 1.18.1) and FFmpeg. This is an offline experiment with project-local ignored inputs, not a clean-checkout release. Existing clips and SRTs, baner.osm, links.csv, class-flow output, GeoTrax frame transforms, checks.csv, lens.csv and the approach30 fleet inputs from [earlier experiments](README.md) are required. Keep the manual check CSVs, road_extension.json and terrain.json for this exact comparison.

1. terrain_fit.py road_points uses the OSM network and SRTs. Only for a terrain refresh: `rtk proxy uv run --no-project --python 3.12 --with rasterio==1.4.4 python optics_runs.py terrain`. Reads small COG windows with bilinear interpolation at pixel centres and queries two Open Topo Data datasets. Inputs and exact endpoints are captured in terrain.json.
2. elevation_check.py checks the raw hypotheses. camera_fit.py rotation caches matched pairs and skips existing files. camera_fit.py angle_check evaluates overlap. optics_runs.py gravity is an optional diagnostic. transfer.py, optics_runs.py transfer_sensitivity and road_runs.py road_replay make the numeric outputs and GeoJSON.
3. elevation_video.py and projection_films.py geo_video require fresh MP4 paths (refuse overwrite). check_elevation.py runs the offline regression checks. The map preview uses synchronized two-second trails; its orientation is camera-relative, not north-up.

## Data references

- [OpenStreetMap contributors, ODbL](https://www.openstreetmap.org/copyright), including the last two linked ways before the merge in road_extension.json.
- [Copernicus GLO-30](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM), [AWS distribution](https://copernicus-dem-30m.s3.amazonaws.com/readme.html). Derived using Copernicus WorldDEM-30, DLR e.V. (2010-2014) and Airbus Defence and Space GmbH (2014-2018), provided under COPERNICUS by the European Union and ESA; all rights reserved.
- [University of Bristol FABDEM 1.2](https://research-information.bris.ac.uk/en/datasets/fabdem-v1-2/) via [Fondazione LINKS](https://huggingface.co/buckets/links-ads/fabdem), non-commercial research comparison only.
- [USGS SRTM](https://www.usgs.gov/centers/eros/science/usgs-eros-archive-digital-elevation-shuttle-radar-topography-mission-srtm-1) via [Open Topo Data](https://www.opentopodata.org/datasets/srtm/), and [ASTER via Open Topo Data](https://www.opentopodata.org/datasets/aster/).
