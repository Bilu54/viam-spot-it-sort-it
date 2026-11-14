# Measured results: Spot it, sort it (armfarm10)

Viam x Intel Robot Hackathon, Track 3, 13-14 Nov 2026. Every number here was measured on the station.
Scores are PatchCore anomaly scores from 0 (looks normal) to 1 (looks anomalous).

## Alignment: before and after

| Model input | Good bolts | Taped bolts | Separable? |
|---|---|---|---|
| Raw 480 px crop (model v1) | 0.51 to 0.98 | 0.60 to 1.00 | No: ranges overlap; bolts near the sheet edge score ~0.9 |
| Aligned crop (model v2) | 0.10 to 0.49 | 0.74 to 1.00 | Yes: clear gap, on the 10 bolts tested |

Alignment = rotate the bolt level, centre it in a 240 px square, keep only the centre object,
paint the background one flat orange, flip so the head is on the right, resize to 256 px.

## Models

| Version | Training data | Good bolts | Taped bolts | Notes |
|---|---|---|---|---|
| v1 | 117 normal / 90 anomalous, raw crops | 0.51 to 0.98 | 0.60 to 1.00 | Reacts to position and angle |
| v2 | 38 normal / 16 anomalous, aligned | 0.10 to 0.49 | 0.74 to 1.00 | Evening light later pushed good bolts to 0.87 |
| v3 | v2 data + ~50 normal / ~15 anomalous, evening light | 0.39 to 0.67 (day 1) | 0.73 to 1.00 (day 1) | Day 2 light: taped 0.85 to 1.00, but good bolts up to 0.91 |
| v4 | v3 data + day 2 crops, day 2 light | 0.26 to 0.66 | 0.44 to 0.93 | Steady on good bolts; misses subtle tape |

Unseen defect (bolt with a nut, never in training): 1.00 on v3.

### v3 against v4, same afternoon (14 Nov)

| Time | Model | Limits (good < / reject >=) | Correct of 6 | Errors |
|---|---|---|---|---|
| 11:35 | v3 | 0.63 / 0.70 | 6 | none |
| 11:38 | v4 | 0.63 / 0.70 | 6 | none |
| 11:43 | v4 | 0.63 / 0.70 | 6 | none |
| 12:39 | v4 | 0.59 / 0.61 | 4 | taped at 0.437 passed; taped at 0.591 held |
| 13:59 | v4 | 0.59 / 0.61 | 3 | good at 0.663 rejected; taped at 0.568 passed; taped at 0.606 held |
| 14:30 | v3 | 0.69 / 0.73 | 4 | good at 0.907 rejected; good at 0.702 held |
| 14:34 | v4 | 0.69 / 0.73 | 5 | taped at 0.559 passed |

Same three bolts scored on both models (14:05): good 0.663 (v4) / 0.637 (v3); taped 0.568 / 0.993; taped 0.606 / 0.882.
The two models fail in opposite directions. The demo ran v4 with limits 0.69 / 0.73.

## Device placement (13 Nov 18:45, same model, same machine)

| Device | Mean inference | p99 | Throughput | Notes |
|---|---|---|---|---|
| Intel Arc iGPU, f32 | 14.8 ms | 14.9 ms | 68 fps | Chosen. At f16 the anomaly map comes back all zeros |
| Core Ultra CPU | 35.9 ms | 42.3 ms | 28 fps | 2.4x slower |
| AI Boost NPU | 34.2 ms | 36.6 ms | 29 fps | 2.3x slower; outputs not verified |

## Timing

| Measure | Value |
|---|---|
| Bolt seen -> first arm motion (lying bolt, no depth read) | 0.3 to 0.6 s |
| Same, when a depth frame is read | 0.3 to 3.3 s extra (network dependent) |
| 6 scattered bolts incl. 1 standing (lay down, re-inspect), with final scan | 55 to 66 s |
| 7 items with final scan, no lay-down (day 1) | 58 s |
| Model training (PatchCore, Viam cloud) | about 2 minutes |
| Raw depth frame over the network | about 1.8 MB per read |

## Calibration

| Map | Method | Error |
|---|---|---|
| Wrist camera pixel -> arm mm | Arm holds the target at 5 spots (4 kept) | <= 3.2 mm |
| Same, taught by hand with teleop (replaced) | Leader-follower teach points | 10 to 18 mm off |
| Overhead camera pixel -> arm mm | 5 blue tape squares on the sheet seen by both cameras; homography | 0.1 to 0.5 mm on the sheet |
| Same with a flat (affine) fit (replaced) | | 6 to 8 mm on the sheet |

Wrist camera scale at home: 0.52 mm per pixel. Closing fingertips drop about 9 mm.

## Bolt finding

| Case | Before | After |
|---|---|---|
| Shiny bolt under day 2 light, measured width | 21 px (half the bolt erased as "sheet") | 42 px (whole bolt), after comparing each pixel with the local sheet colour |
| Short hex bolt lying down, length / width | about 1.7, taken for standing (limit was 1.6) | lying: round < 1.3 is standing, stubby < 2.0 is decided by depth (> 30 mm = standing) |
| Lying thick bolt, depth height | 16 to 25 mm | |

## Known limits

- Tape that is small, or facing away from the camera, can pass as good (one top-down view sees half the bolt)
- Thin standing bolts are unreliable: the shiny tip often gives no depth reading
- Touching bolts merge into one object; bolts at the edge of the camera crop are never picked
- All score ranges come from small samples (6 to 10 bolts per run)
