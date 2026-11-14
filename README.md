# Spot it, sort it: armfarm10

Viam × Intel Robot Hackathon: *Edge of Intelligence*, Track 3 (NYC, 13–14 Nov 2026).

A UFactory xArm6 with a wrist RealSense inspects bolts on an orange sheet. An anomaly model
running on the station's Intel Arc iGPU scores each bolt. The arm then picks it and drops it
in the **good**, **reject** or **hold** bin, and logs every decision.

## How one item flows

```
home pose ─► wrist camera (train-cam crop) ─► find bolt (colour mask)
          ─► anomaly score (PatchCore, OpenVINO, Arc GPU f32)
          ─► decide: good < 0.63 ≤ hold < 0.70 ≤ reject  ─► LOG LINE
          ─► pixel→arm XY (4-point calibration) + wrist angle (image angle − 90°)
          ─► hover 290 mm ─► down 178 mm ─► grab ─► check gripper pos (miss → re-locate, retry)
          ─► home ─► drop-<bin> ─► open ─► home
```

## Design choices (for the judges)

| Choice | Why |
|---|---|
| Orange sheet as the inspection zone | High contrast with silver bolts and blue tape; no tape border in view, so tape only ever means "defect" |
| Inspect only at `home-pose`, cropped to the sheet | Fixed view means a fixed calibration and a consistent model input |
| Colour mask to locate the bolt (no ML) | Deterministic, fast, gives centre and angle for the grasp |
| 4-point teach calibration, pixel → arm | Measured, not modelled: 4.7 mm error on a held-out point; residuals ≤ 2 mm; gripper tolerates ~±30 mm |
| Anomaly model, not object detection | Learns "normal" from good parts, so it can flag a defect type it has never seen |
| Locate → align → inspect (`vision/align.py`) | Bolts rotated to one pose, head right, flat background, so the model learns bolts, not positions or shadows |
| Three-way decision with a **hold** band | Uncertain parts go to a human instead of the wrong bin |
| **Scattered bolts: most isolated first** | Gap from each bolt's outline to every other blob; pick the largest gap. Neighbour under 60 mm → open the fingers only to bolt width + 30 mm (`gripper set`), so they don't clip it. Alignment flattens neighbours out of the model's view |
| **Standing bolts picked top-down** | Depth gives height when it can (fingers close 15 mm below the top). The shiny tip of a small standing bolt often returns no depth, so a low reading is never trusted: try high (z 205), and on a miss come lower (188, then 175). A tall bolt is caught high and the palm never lands on it; a short one is missed harmlessly, then caught. Lying bolts skip depth (always z 175), which saves ~1 s of latency |
| **Standing bolt → hold** (length/width < 1.6) | From above, a standing bolt's shaft is hidden, so no model can inspect it; v2 scored 6 standing good bolts 0.40–1.00. Lying bolts measure ≥ 2.25 |
| **Final scan until the sheet is empty** | After the expected count, keep sorting until the sheet has been empty for 3 s (cap: +4 items, 290 s). Catches a bolt dropped back onto the sheet |
| **Still-holding check at the bin** | Gripper position re-read before opening; a lost bolt is logged "dropped in transit", not "placed" |
| Gripper position check after grab | Fingers stopping short (pos ~178) = holding; near 0 = missed, so re-locate and retry (recovery) |
| PatchCore on **Arc GPU, f32** | NPU can't compile PatchCore; GPU 23–31 ms vs CPU 75 ms; f16 zeroes the anomaly map |

## Setup (Windows PowerShell)

```powershell
pip install -r requirements.txt
$env:VIAM_API_KEY = "<from the machine's CONNECT tab>"
$env:VIAM_API_KEY_ID = "<from the machine's CONNECT tab>"
```

## Use

```powershell
python sort_loop.py home                       # arm to home
python sort_loop.py score                      # score bolts by hand, no motion
python sort_loop.py run --items 6              # the judged run; writes logs/run_*.csv
python sort_loop.py capture --label normal     # model v2: save aligned crops (Enter per bolt)
python sort_loop.py capture --label anomalous
python upload_dataset.py --dataset-id <ID>     # upload crops tagged for training
```

Model v2 (aligned crops) is the default. `--raw` sends the unaligned crop, for model v1 only.

## Files

| Path | What |
|---|---|
| `sort_loop.py` | The whole cell: run / score / capture / home |
| `vision/find_bolt.py` | Orange-sheet colour mask → bolt centre, angle, size |
| `vision/align.py` | Rotate, flip, flatten and resize a bolt to the model's standard view |
| `calibration/teach_points.jsonl` | The 4 teach points (pixel ↔ arm position) |
| `calibration/pixel_to_world.json` | Fitted affine map |
| `calibration/pick_params.json` | Pick height, XY correction, wrist-angle rule |
| `upload_dataset.py` | Upload training crops to a Viam dataset |

## Station config (Viam, armfarm10)

`train-cam` (crop of `cam`), `zone-cam` (crop of `overview-cam`), `ov-diag`, `ov-anomaly`
(`viam:openvino:mlmodel`, GPU, f32), `anomaly` (`viam-labs:anomalib:vision`), switches
`home-pose`, `drop-good`, `drop-reject`, `drop-hold` (`erh:vmodutils:arm-position-saver`).

## Model history

| Version | Input | Data | Training AUROC / F1 | Live result (10 bolts) |
|---|---|---|---|---|
| reference `fastener-patchcore` | raw crop | another station | n/a | everything 1.0: wrong station, light, pose |
| v1 | raw 480 px crop | 117 normal / 90 anomalous, timed burst | 0.915 / 0.945 | overlap: good 0.51 to 0.98, taped 0.60 to 1.00; edge bolts score high |
| v2 | **aligned** bolt crop | 38 normal / 16 anomalous, one shot per Enter | 0.50 / 0.84* | **clean gap**: good 0.10 to 0.49, taped 0.74 to 1.00 |
| v3 | aligned | v2 data + ~50 normal / ~15 anomalous under evening light | see job 6af7a983 | good 0.39 to 0.67, taped 0.73 to 1.00; robust to the light change that pushed v2's good bolts to 0.87 |

\*v2's training AUROC is not meaningful: with only ~8 held-out normals the exported, normalised
scores saturate in the job's own test. Live scoring on the station is what counts.

## Device placement (measured on armfarm10, 13 Nov 18:45)

Same model (v2 PatchCore, 256×256), `ov-diag` `benchmark`, batch 1:

| Device | Mean | p99 | Throughput | Notes |
|---|---|---|---|---|
| **Arc B390 iGPU (f32)** | **14.8 ms** | **14.9 ms** | **68 fps** | Chosen. f32 required: at f16 the anomaly map comes back all zeros |
| Core Ultra X7 358H CPU | 35.9 ms | 42.3 ms | 28 fps | 2.4× slower, more jitter |
| AI Boost NPU | 34.2 ms | 36.6 ms | 29 fps | Compiled for this export (the handout says the reference PatchCore did not); 2.3× slower than the GPU, FP16/INT8 only |

Live service stats on the GPU: 169 calls, 0 errors. Inference is about 15 ms of the ~0.8 s from
"bolt appears" to "arm moves"; the rest is waiting for the bolt to sit still, two frames, and the network.

## What failed, and what we changed

1. **Reference model** (`fastener-patchcore`) scored everything 1.0: trained on another station.
2. **v1 model** confused position with defects: it saw the whole crop, so edge shadows and glare looked anomalous. Fix: **locate → align → inspect**.
3. **v2 training AUROC 0.50** looked like failure; live scoring showed a clean gap. Lesson: test on the robot, not only the metric.
4. **Small bolts missed.** First cause: teleop teach points carried 3–6° gripper tilt (10–18 mm error); fixed with robot-held calibration (≤3 mm). Second cause: the gripper's fingertips **drop ~9 mm while closing** (paper tests: open tips touch at z 163, closed at z 172), so a "just above the sheet" pick drove the fingers into it. Pick height set from the closed geometry: z 175.
5. **Org-wide tag accident:** a bash multi-line command pasted into PowerShell ran without filters. Lesson: one-line commands, and scope every bulk operation to machine and time.
