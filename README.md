# Spot it, sort it: armfarm10

Viam × Intel Robot Hackathon: *Edge of Intelligence*, Track 3 (NYC, 13–14 Nov 2026).

A UFactory xArm6 with a wrist RealSense inspects bolts on an orange sheet. An anomaly model
running on the station's Intel Arc iGPU scores each bolt. The arm then picks it and drops it
in the **good**, **reject** or **hold** bin, and logs every decision.

## How one item flows

```
home pose ─► wrist camera (train-cam crop) ─► find bolt (colour mask)
          ─► anomaly score (PatchCore, OpenVINO, Arc GPU f32)
          ─► decide: good < 0.88 ≤ hold < 0.97 ≤ reject  ─► LOG LINE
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

Add `--aligned` to `run` and `score` once a model trained on aligned crops is deployed.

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
