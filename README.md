# slowtrack: tracking people when the robot can't run at 30 Hz

[![CI](https://github.com/HessamKaveh/object-tracking-sort/actions/workflows/ci.yml/badge.svg)](https://github.com/HessamKaveh/object-tracking-sort/actions/workflows/ci.yml) ![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg?logo=pytorch&logoColor=white) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Tracking benchmarks run at 25–30 Hz. Robots usually don't: the person detector shares a GPU, runs on an embedded board, and its results arrive late. **`slowtrack`** is a SORT/BYTE tracker built for that case, together with the MOT17 studies behind each design choice:

- **Life cycle in seconds, not frames**, plus **camera-motion compensation** from the images themselves. At **6 Hz it keeps identities better (67.0 IDF1) than stock SORT at 30 Hz (63.3)** ([study](#stress-test-how-slow-can-the-perception-loop-get)).
- **`where_now(t)`:** where each person is *now*, given stale detections, as a forecast box plus a **conformal safety margin** that grows with staleness ([study](#where-is-the-person-now-latency-aware-conformal-safety-margins)).
- **Margins that repair themselves online.** An offline 90 % margin covers only 32 % of people in the hardest held-out scene. The tracker's own later detections tell it when a margin was too small, and **online quantile tracking brings that scene back to 88 %** without stopping the robot ([study](#can-the-margins-repair-themselves-online)).

<p align="center"><img src="results/slowtrack_MOT17-13.gif" width="80%"></p>

*MOT17-13 (camera on a turning bus, val half), fine-tuned YOLO11s at **3 Hz with 200 ms latency**. Thin grey: the last published box, which a naive pipeline would hand to the controller. Shaded: `where_now` forecast + 90 % margin at the current camera frame. Over these 6 s the tracker's own self-check measured 96 % coverage (98 forecasts).*

## Quickstart

```bash
pip install "slowtrack[yolo] @ git+https://github.com/HessamKaveh/object-tracking-sort"
slowtrack demo --source robot_cam.mp4 --rate 3 --latency 0.2      # simulate a slow, delayed detector
```

```python
from slowtrack import SlowTracker

trk = SlowTracker(rate_hz=3)                                  # 90 % margins, online repair on
# whenever the detector delivers (late): the image it ran on and that image's capture time
trk.update(det_image, boxes_xyxy, scores, t=capture_time)
# at control rate, with the newest camera image (used for ego-motion; or pass ego=2x3 from odometry)
for p in trk.where_now(t_now, frame=latest_image):
    p.id, p.box, p.region, p.margin_px, p.staleness           # region = box grown by the margin
    if overlaps(p.region, robot_zone):
        robot.slow_down()
```

- **Staleness** is `t_now − capture time` of the last processed frame, so it includes the latency automatically.
- **Margins** come from a conformal schedule over staleness bins from 0 to 1 s. It ships calibrated on the MOT17 val halves (YOLO11s, 3–30 Hz, 0–500 ms latency) for α = 0.2, 0.1 and 0.05, in two versions: with ego-motion and without it (wider).
- **Beyond 1 s of staleness** the margin is `inf`. The calibration says nothing there, so the robot should stop or slow down.
- **Online repair:** when a later detection shows where a person really was at an earlier `where_now` query, the margin of that staleness bin is steered toward the target miss rate. `trk.schedules["Kalman + ego"].observed_coverage` is a running self-check.

## Results: MOT17 val-half (7 sequences)

<p align="center"><img src="results/hero_MOT17-03.gif" width="80%"></p>

*MOT17-03 from the MOT17 **test** set (never used for training or tuning; first 7 s of the MOTChallenge preview video; [CC BY-NC-SA 3.0](https://motchallenge.net/data/MOT17/), so this GIF is shared under the same licence), tracked with the fine-tuned YOLO11s + SORT/BYTE via `src/track.py`. Box colour / number = track identity.*


| Detector | Tracker | **MOTA** ↑ | **IDF1** ↑ | IDSW ↓ | FP ↓ | FN ↓ | Recall | Precision | MT ↑ | ML ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| Public FRCNN | SORT | 46.5 | 57.0 | 184 | 341 | 28,405 | 47.4 | 98.7 | 62 | 124 |
| Public FRCNN | SORT + BYTE | 46.8 | 57.1 | 188 | 473 | 28,093 | 48.0 | 98.2 | 64 | 122 |
| YOLO11s (COCO) | SORT | 37.2 | 51.1 | 136 | 1,631 | 32,174 | 40.5 | 93.1 | 60 | 139 |
| YOLO11s (COCO) | SORT + BYTE | 42.4 | 56.2 | 144 | 2,692 | 28,271 | 47.7 | 90.5 | 76 | 121 |
| **YOLO11s (MOT17 fine-tuned)** | **SORT** | **53.3** | **64.6** | 285 | 4,489 | 20,454 | 62.2 | 88.2 | 92 | 93 |
| YOLO11s (MOT17 fine-tuned) | SORT + BYTE | 53.2 | 63.3 | 352 | 7,795 | **17,167** | **68.2** | 82.5 | **108** | **69** |

**Findings:**
- **The detector matters most.** With an identical tracker, fine-tuning YOLO11s on the MOT17 train halves raises MOTA from 37.2 to **53.3** (+16.1) and IDF1 from 51.1 to **64.6**. COCO "person" boxes miss many small, occluded and crowded pedestrians (recall 40.5 %). The fine-tuned detector reaches 62 % recall and also beats the public Faster R-CNN detections by 6.8 MOTA.
- **BYTE helps most when the detector is weak or miscalibrated.** Recovering low-score boxes in a second association round adds +5.2 MOTA / +5.1 IDF1 for the COCO detector. With the fine-tuned detector, BYTE raises recall (68 %) and mostly-tracked identities (108 vs 92) but adds about the same number of false positives, so MOTA stays flat. That precision/recall trade-off is tunable through the thresholds.
- **ID switches grow with recall.** More detected people in crowds means more chances to swap identities. SORT has no appearance model, so IDSW is its main weakness, and an appearance-based tracker (DeepSORT, BoT-SORT) would be the next step.

### Per-sequence (fine-tuned YOLO11s + SORT + BYTE)

| Sequence | Scene | MOTA | IDF1 | IDSW |
|---|---|---|---|---|
| MOT17-02 | crowded square, static camera | 32.0 | 41.7 | 120 |
| MOT17-04 | dense crowd at night, elevated view | 60.0 | 75.0 | 69 |
| MOT17-05 | street, moving camera (low) | 48.2 | 54.5 | 50 |
| MOT17-09 | shopping street, static | 65.7 | 68.3 | 20 |
| MOT17-10 | night street, moving camera | 54.5 | 60.5 | 33 |
| MOT17-11 | shopping mall, moving camera | 61.1 | 57.3 | 26 |
| MOT17-13 | bus-mounted camera, fast motion | 46.7 | 53.2 | 34 |

The hardest sequences are MOT17-02, with heavy occlusion and many small distant people, and MOT17-13, where fast camera motion breaks the constant-velocity Kalman model.

<p align="center"><img src="results/demo_MOT17-09.gif" width="65%"></p>

*MOT17-09 (val half), fine-tuned YOLO11s + SORT. Box colour / number = track identity.*

## Stress test: how slow can the perception loop get?

On a robot the person detector rarely runs at camera rate. It shares a GPU with other networks, runs on an embedded board, or the planner only asks for people a few times per second. Benchmarks report trackers at 25–30 Hz, so this study keeps the detections fixed and changes only **how often the tracker sees them**: every sequence is processed every *k*-th frame, with *k* = round(camera fps / target Hz), and scored on the processed frames only. Every phase offset 0…*k*−1 is run and pooled, so each rate still uses every val-half frame once.

<p align="center"><img src="results/framerate/framerate_stress.png" width="100%"></p>

**(a) The problem, measured without any detector.** For the same ground-truth person in two consecutive processed frames, the share of pairs with IoU < 0.3 (which an IoU-gated tracker cannot link even with a perfect detector) rises from 0.04 % at 30 Hz to 8.7 % at 3 Hz and 15 % at 2 Hz, even with a constant-velocity prediction.

**(b–d) What breaks, and what fixes it** (fine-tuned YOLO11s, MOT17 val-half, IDF1 / MOTA):

| Tracker | 30 Hz | 10 Hz | 6 Hz | 3 Hz | 2 Hz |
|---|---|---|---|---|---|
| Stock SORT + BYTE | 63.3 / 53.2 | 61.7 / 51.3 | 59.5 / 47.9 | 53.8 / 39.9 | 50.3 / 34.8 |
| + time-aware life cycle | 63.4 / 53.1 | 63.1 / 51.5 | 60.1 / 50.0 | 54.7 / 44.6 | 51.5 / 39.8 |
| + time-aware + GIoU association | 60.1 / 51.8 | 61.1 / 50.0 | 59.4 / 47.8 | 55.2 / 41.2 | 51.5 / 36.5 |
| **+ time-aware + camera-motion compensation** | **65.8 / 53.2** | **67.3 / 54.0** | **67.0 / 54.2** | **62.6 / 49.5** | **58.0 / 44.4** |
| Oracle detector (GT boxes), stock SORT + BYTE | 98.0 / 99.0 | 92.8 / 94.2 | 87.5 / 88.1 | 77.0 / 74.6 | 69.8 / 64.7 |
| Oracle detector, + time-aware + CMC | 98.9 / 99.4 | 99.0 / 99.6 | 97.2 / 99.2 | 88.1 / 93.2 | 79.2 / 84.8 |

**Findings:**
- **Stock SORT loses people before it loses identities.** Its life cycle is counted in *calls*: `min_hits = 3` means 0.1 s at 30 Hz but 1 s at 3 Hz, so recall drops from 68 % to 52 % at 3 Hz. Expressing confirmation (0.1 s) and deletion (1 s) in seconds gives the recall back (+4.7 MOTA at 3 Hz), but it exposes the identity problem that the missing tracks had been hiding.
- **The bottleneck is not the IoU gate.** The obvious fix, a similarity that still ranks boxes that no longer overlap (low-IoU threshold, GIoU, DIoU; thresholds chosen on the *train* half), moves IDF1 by only −3 to +2.5 points. With **perfect detections**, ID switches at 3 Hz still hit 15 % of boxes, about the share that a *stationary* predictor cannot link in (a). The motion model is the problem.
- **It is the camera that moves, not the people.** Split by camera (d): on the 3 static-camera sequences, stock SORT holds IDF1 ≈ 66 down to 6 Hz. On the 4 moving-camera sequences (handheld, vehicle-mounted) it falls from 57.0 at 30 Hz to 41.6 at 6 Hz and 28.3 at 3 Hz. Between two processed frames, ego-motion shifts every box together, and a per-person constant-velocity Kalman filter cannot represent that. A robot-mounted camera is exactly this case.
- **Camera-motion compensation fixes most of it, with no learning and no tuning.** A global similarity transform between processed frames (Lucas–Kanade on background corners, people masked out, RANSAC; `src/cmc.py`) is applied to every Kalman state before prediction. On moving-camera sequences, IDF1 at 6 Hz goes from 41.6 to **66.3**. Overall, the tracker at **6 Hz (67.0 IDF1) beats stock SORT at 30 Hz (63.3)**, and at 3 Hz it keeps 62.6. With an oracle detector, IDF1 stays ≥ 97 down to 6 Hz. In practice, a robot can run this detector 5× less often and still keep identities as well as stock SORT does at full rate.
- **Where it still fails:** below ~3 Hz, people in crowds turn and cross between updates. GIoU on top of CMC halves ID switches (oracle IDF1 at 3 Hz 88 → 90), but with a real detector its looser gate also links false positives (−2.7 IDF1), so it is off by default. Appearance is tested in the [follow-up](#follow-up-does-appearance-rescue-a-slow-tracker).

Same trends with the public FRCNN detections (stock 44.9 → CMC 54.7 IDF1 at 3 Hz); all numbers are in `results/framerate/sweep_val_half.json`, the train-half threshold search is in `results/framerate/tuned_thresholds.json`, and the GT diagnostic is in `results/framerate/gt_ceiling.json`.

```bash
python src/cmc.py                                        # camera-motion transforms for every stride (cached)
python src/framerate_study.py ceiling                    # (a) detector-free diagnostic
python src/framerate_study.py tune                       # thresholds on the train half (public FRCNN)
python src/framerate_study.py sweep --dets yolo11s_mot17 public_frcnn oracle_gt
python src/framerate_study.py plot
python src/track.py --source robot_cam.mp4 --weights runs/mot17_yolo11s/weights/best.pt --stride 10 --cmc
```

## Follow-up: does appearance rescue a slow tracker?

Below ~3 Hz, people turn and cross between updates, so the motion cue weakens. Appearance does not depend on the update rate, which makes it the obvious candidate to fill the gap. The question is how much of it is needed: is a zero-shot foundation model good enough, or does it take a ReID network trained on pedestrians?

**Embedders** (all L2-normalised, same tracker, BoT-SORT-style fusion `min(1 − IoU, cosine distance)` with a loose motion gate of one body height; `src/reid.py`, `src/appearance_study.py`):
- **ImageNet ResNet-18**, zero-shot;
- **DINOv2 ViT-S/14**, zero-shot (a self-supervised foundation model);
- **MOT17 ReID**: ResNet-18 with BNNeck, cross-entropy + batch-hard triplet, 4k steps. The two halves of a MOT17 sequence show the *same people*, so a ReID net trained on train halves would have seen every val identity. Instead it is trained **cross-fold by sequence**: the model trained on {10, 11, 13} embeds {02, 04, 05, 09}, and vice versa. No sequence is embedded by a network that saw it.
- **Threshold:** each embedder's appearance threshold is set on the **train half**, as the cosine distance that only 1 % of *nearby different people* fall under. At that operating point, the same person 1 s later is accepted 48 % of the time with MOT17 ReID, 35 % with ImageNet and 31 % with DINOv2.

<p align="center"><img src="results/appearance/appearance_vs_motion.png" width="100%"></p>

**(a) Which cue identifies people between updates?** (val-half ground truth, rank-1 among everyone in the earlier frame)

| Cue | 30 Hz | 6 Hz | 3 Hz | 2 Hz |
|---|---|---|---|---|
| Constant-velocity IoU | 99.9 | 98.3 | 92.5 | 86.9 |
| … + camera-motion compensation | 99.9 | 99.0 | **97.0** | 94.3 |
| ImageNet ResNet-18 | 98.2 | 89.3 | 80.0 | 74.6 |
| DINOv2 ViT-S/14 | 97.2 | 86.8 | 77.5 | 71.9 |
| MOT17 ReID (cross-fold) | 99.3 | 94.5 | 88.9 | 85.2 |
| CMC motion + ReID (sum of similarities) | 99.9 | 99.2 | **97.6** | **95.8** |

**(b) Tracking IDF1** (fine-tuned YOLO11s, MOT17 val-half):

| Tracker (all time-aware + BYTE) | 30 Hz | 10 Hz | 6 Hz | 3 Hz | 2 Hz |
|---|---|---|---|---|---|
| Stock SORT + BYTE (reference) | 63.3 | 61.7 | 59.5 | 53.8 | 50.3 |
| CMC, motion only | 65.8 | 67.3 | 67.0 | 62.6 | 58.0 |
| CMC + ImageNet | 64.6 | 64.5 | 63.4 | 60.5 | 57.7 |
| CMC + DINOv2 | 63.8 | 65.5 | 65.3 | 62.1 | 58.2 |
| **CMC + MOT17 ReID** | 66.0 | **68.7** | **67.8** | **64.4** | **61.6** |
| MOT17 ReID, *no* CMC | 65.8 | 66.6 | 64.7 | 60.7 | 57.9 |

**Findings:**
- **Appearance does not depend on frame rate, but it still gets worse at low rates.** With a 0.3 s or longer gap, people turn, change scale and become occluded. Every embedder loses 14–25 points of rank-1 from 30 to 2 Hz, and compensated motion stays the stronger cue at every rate.
- **Occlusion is what limits appearance.** At 3 Hz, a quarter of all MOT17 pairs are < 25 % visible. There, ReID ranks the right person first only 69 % of the time, against 98 % for fully visible people; boxes under 80 px reach 77 % (`results/appearance/appearance_by_visibility_3hz.json`).
- **A zero-shot foundation model is not a free ReID.** DINOv2 and ImageNet features *lower* IDF1 compared with motion alone (−1.7 to −3.6 at 6 Hz with YOLO11s), and DINOv2 is the weakest embedder in (a). They describe pose, background and clothes colour of whole scenes, not the identity of a pedestrian among similar-looking ones.
- **Pedestrian ReID helps where motion runs out.** It gains +0.2 to +1.4 IDF1 at 6–30 Hz, **+1.8 at 3 Hz and +3.6 at 2 Hz**, and +6.0 on moving-camera sequences at 2 Hz. The two cues are complementary only at the margin: at 3 Hz, ReID rescues 1.9 % of the pairs that motion gets wrong.
- **Appearance cannot replace ego-motion compensation.** Without CMC, ReID on moving-camera sequences at 3 Hz reaches 50.6 IDF1, against 59.4 with CMC alone and 63.0 with both. For a robot running a slow loop, the order of priorities is: life cycle in seconds, then CMC, then a pedestrian-trained ReID. Combined, they lift IDF1 at 3 Hz from 53.8 to **64.4**, above stock SORT at 30 Hz.
- A longer 3 s memory for re-identification changes little (±0.1 at 3–2 Hz; +1.4 at 30 Hz). On MOT17, most identity losses happen during an occlusion, not after a long gap.

Same ranking with the public FRCNN detections and with the oracle detector; all numbers are in `results/appearance/`. The ReID checkpoints are attached to the [v1.2.0 release](https://github.com/HessamKaveh/object-tracking-sort/releases/tag/v1.2.0).

```bash
python src/reid.py crops && python src/reid.py train --fold A && python src/reid.py train --fold B
python src/reid.py embed --dets yolo11s_mot17 public_frcnn oracle_gt
python src/appearance_study.py embed_train && python src/appearance_study.py calibrate
python src/appearance_study.py cues && python src/appearance_study.py why
python src/appearance_study.py sweep && python src/appearance_study.py plot
python src/track.py --source robot_cam.mp4 --weights runs/mot17_yolo11s/weights/best.pt --stride 10 --cmc \
                    --reid weights/reid_r18_embeds_foldA.pt
```

## Where is the person *now*? Latency-aware conformal safety margins

A robot does not act on the frame the detector saw. The detection of frame *f* reaches the controller only after a **latency** *L* (inference, transport, queueing), and the controller keeps using it until the next one arrives. By the time it acts, the information is stale by *L* plus up to one update period. For safe human–robot interaction, the useful output is therefore not the box at frame *f* but a **region that contains the person now**, with a known probability.

**Setup** (`src/latency_study.py`):
- **Grid:** the tracker (time-aware + CMC, fine-tuned YOLO11s) runs at 30, 10 and 3 Hz, each with 0, 100, 200 and 500 ms latency. At every camera frame *q*, every ground-truth person the tracker knows (an output track matched to them at the last available processed frame) is predicted three ways:
  - **hold last:** the last published box, which is what a naive pipeline gives the controller;
  - **Kalman:** the constant-velocity forecast to *q*;
  - **Kalman + ego:** the same forecast, then moved by the camera's own motion between the last processed frame and *q* (composed frame-to-frame CMC). On a robot this comes from odometry, and the image itself arrives without the detector's latency.
- **Score:** the margin, in predicted-box heights, by which the prediction must grow on every side to contain the true box.
- **Margins:** split conformal prediction, **Mondrian by staleness** (7 bins from 0 to 1 s), at 90 % and 95 %.
- **Calibration is leave-one-sequence-out:** each sequence's margins are calibrated on the other six, so coverage is measured on an unseen scene (a test under scene shift, not an i.i.d. claim). 1.1 M person-queries with YOLO11s, 1.6 M with ground-truth boxes.

<p align="center"><img src="results/latency/latency_margins.png" width="100%"></p>

**Moving-camera sequences, 90 % target:** mean conformal margin (≈ metres, for a 1.7 m person) / coverage on held-out sequences.

| Update rate, latency | hold last | Kalman + ego |
|---|---|---|
| 30 Hz, 0 ms | 0.29 m / 96.6 % | 0.28 m / 96.3 % |
| 10 Hz, 100 ms | 0.37 m / 86.1 % | **0.31 m / 96.2 %** |
| 3 Hz, 100 ms | 0.47 m / 81.9 % | **0.35 m / 92.4 %** |
| 3 Hz, 500 ms | 0.78 m / 74.7 % | **0.55 m / 86.9 %** |
| All cells, all 7 sequences | 0.55 m / 90.0 %, worst sequence **32 %** | **0.36 m / 89.3 %, worst sequence 86 %** |

**Findings:**
- **A 90 % margin that holds on average can fail badly in one scene.** With "hold last" or a plain Kalman forecast, pooled coverage is exactly 90 %, but on MOT17-13 (camera on a turning bus) only **32 %** of people are inside their margin. The other scenes are over-covered and hide it. Reporting average coverage alone would have certified an unsafe system.
- **Compensating ego-motion is what makes the guarantee transfer.** The same conformal procedure on "Kalman + ego" keeps the worst held-out sequence at **86 %** (89 % at the 95 % target), and shrinks the mean margin by 35 % (0.55 → 0.36 m). On moving cameras, the 90th-percentile error at 0.5 s staleness drops from 0.90 to 0.29 body heights (a).
- **Forecasting the person's own motion pays off only with clean boxes; forecasting the camera's always does.** With ground-truth boxes on static cameras, the Kalman forecast halves the 90th-percentile margin at 0.5 s (0.22 → 0.12 body heights). With the real detector it gains only 0.02, because box noise from occlusion swamps the person's displacement.
- **At low staleness, the floor is detector error, not motion.** Even at zero staleness, the fine-tuned detector needs a 0.2-body-height margin on the crowded static scenes, against 0.02 with ground-truth boxes. Detected boxes cover the visible part of an occluded person, while the true extent is larger. Better detection buys more safety margin than better forecasting up to about 0.3 s.
- **Conditioning on camera motion is not enough on its own.** A Mondrian split by staleness × (camera moving / static), which a robot could get from odometry, equalises static and moving coverage (88–90 %) but leaves MOT17-13 at 31 % without ego compensation. The bus moves faster than any calibration scene. Conformal guarantees inherit the coverage of their calibration data; compensation shrinks the shift instead of relying on calibration to cover it.

All tables are in `results/latency/conformal_yolo11s_mot17.json` (with per-cell, per-sequence and 95 % results) and `conformal_oracle_gt.json`.

```bash
python src/latency_study.py collect --dets yolo11s_mot17 oracle_gt
python src/latency_study.py conformal --dets yolo11s_mot17 oracle_gt
python src/latency_study.py plot
```

## Can the margins repair themselves online?

The latency study ends with a problem. The offline margins hold 90 % on average, but on MOT17-13 only **32 %** of people are inside their margin (86 % with ego-motion compensation). A robot cannot know in advance that its scene is the hard one. It does, however, get **free feedback**: every new detection shows where a person really was at a moment the tracker made a forecast for. Two online methods use that feedback (`src/online_study.py`):

- **ACI** (adaptive conformal inference; Gibbs & Candès, NeurIPS 2021) moves one miss level α_t: α ← α + γ(0.1 − miss), and the margin is the offline quantile at 1 − α_t. When α_t drops below 0 the margin becomes **infinite**, which for a robot means *stop*.
- **QT** (quantile tracking; Angelopoulos, Barber & Bates, "Conformal PID control", NeurIPS 2023) moves the margin of each staleness bin directly: q ← q + η·q₀·(miss − 0.1). Margins stay finite.

Both guarantee long-run coverage on **any** sequence, with no exchangeability assumption. **Protocol:** each of the 216 (sequence, rate, phase, latency) streams of the latency study is replayed in time order. The starting margins come from the other six sequences (LOSO, as before). A query's outcome is revealed only **latency + one update period** after it was made, as on a robot that has to wait for the next detection.

<p align="center"><img src="results/online/online_aci.png" width="100%"></p>

**Fine-tuned YOLO11s, 90 % target, all rates and latencies:**

| Forecast | Margins | Overall coverage | **Worst held-out sequence** | Worst 10 s window | Median margin | Told to stop (∞) |
|---|---|---|---|---|---|---|
| hold last | offline LOSO | 90.0 % | 32.4 % | 8 % | 0.52 m | 0 % |
| hold last | online ACI, γ = 0.005 | 90.0 % | 88.8 % | 82 % | 0.38 m | 10.1 % (**52 % on MOT17-13**) |
| hold last | online QT, η = 0.1 | 89.4 % | 86.6 % | 77 % | 0.77 m (1.31 m on MOT17-13) | 0 % |
| Kalman + ego | offline LOSO | 89.3 % | 85.8 % | 53 % | 0.34 m | 0 % |
| Kalman + ego | online ACI, γ = 0.005 | 90.1 % | 89.8 % | 82 % | 0.29 m | 16.3 % (26 % on static MOT17-04) |
| **Kalman + ego** | **online QT, η = 0.03 (`slowtrack` default)** | **89.8 %** | **88.3 %** | **80 %** | **0.39 m** | **0 %** |

Margins in metres assume a 1.7 m person. Every step size, and the plain Kalman forecast, are in `results/online/online_aci_yolo11s_mot17.json`.

**Findings:**
- **Feedback repairs the guarantee where offline calibration cannot.** With online updates, the worst held-out scene goes from 32 % to 87–89 % coverage, with no odometry and no retraining. Calibration data from other scenes was the problem, and the deployment's own detections fix it.
- **Without ego-motion compensation, the repair is expensive.** On MOT17-13, ACI tells the robot to stop for **52 %** of the queries. QT stays finite, but only by growing the median margin there to **1.3 m**. The online method fixes the guarantee, not the forecast.
- **With ego-motion compensation it is cheap.** Kalman + ego + QT keeps every sequence at ≥ 88 %, never says stop, and needs a median margin of 0.39 m (0.36 m on MOT17-13). This is the default in `slowtrack`.
- **ACI's single miss level overreacts.** It shares one α across staleness bins, so misses at long staleness push margins at *every* staleness to infinity. That even happens on the easy static scene MOT17-04 (26 % stop). Per-bin quantile tracking does not have this failure.
- **Long-run is not short-term.** Both methods guarantee coverage in the long run. Over the worst 10 s window, coverage still dips to ~80 %, because the margins need a few seconds of feedback to catch up after a sudden change, such as the bus starting to turn. A safety controller should treat this as a known transient.
- **Caveat:** in this study the ground-truth box stands in for the later observation. In `slowtrack` the feedback is the tracker's own next detection, so the margins target coverage of *detected* boxes, which includes detector noise.

```bash
python src/latency_study.py collect --dets yolo11s_mot17      # stores query frame + phase (cache/latency_scores_*.npy)
python src/online_study.py                                    # replays, figure, results/online/
python src/online_study.py export                             # shipped schedule -> slowtrack/data/
```

## Protocol

- **Split:** the standard *half-train / half-val* protocol used in the ByteTrack and FairMOT ablations. Each of the 7 MOT17 training sequences is cut in time: the first half of the frames is used to fine-tune the detector and the second half is used only for evaluation. The images are the same across the DPM/FRCNN/SDP copies, so the FRCNN copy is used.
- **Metrics:** CLEAR-MOT (MOTA, IDSW, FP, FN) and IDF1, computed with `motmetrics` and IoU threshold 0.5. Predictions matched to *distractor* ground truth (person on vehicle, static person, distractor, reflection; classes 2, 7, 8, 12) are removed before scoring, as in the official MOTChallenge / TrackEval preprocessing. Only pedestrians (class 1) with the `consider` flag set count as targets, with no visibility threshold.
- **Detector fine-tune:** YOLO11s (COCO init), MOT17 train halves (classes 1/2/7 → `person`), the last 10 % of each half for validation, 12 epochs at 1088 px, batch 2. Detection mAP50-95 rose from 0.51 to 0.62 on the held-out frames.

## Tracker

| | |
|---|---|
| State | Kalman filter on [u, v, s, r, u̇, v̇, ṡ], constant velocity; the original SORT noise settings |
| Association | Hungarian matching on IoU (≥ 0.3) between Kalman predictions and detections with score ≥ 0.5 (GIoU / DIoU optional) |
| Appearance | optional: min(1 − IoU, cosine distance) fusion, EMA track embedding (`Tracker.update(..., feats=F)`) |
| Camera motion | optional: 2×3 similarity transform per update applied to state and covariance (`Tracker.update(..., warp=A)`) |
| BYTE stage | still-unmatched tracks are matched to the low-score detections (0.1–0.5); a new track starts only from a detection with score ≥ 0.6 |
| Life cycle | track confirmed after 3 hits, deleted after 30 missed frames |

## Dataset

[MOT17](https://motchallenge.net/data/MOT17/), training set (7 sequences, 5,316 frames, ground truth and public DPM/FRCNN/SDP detections).

```bash
wget https://motchallenge.net/data/MOT17.zip && unzip MOT17.zip
export MOT17_ROOT=$PWD/MOT17
```

## Usage

```bash
pip install -r requirements.txt
cd weights && python ../src/finetune_detector.py --epochs 12 --batch 2 --imgsz 1088 && cd ..
python src/detect.py --weights weights/yolo11s.pt --name yolo11s_coco                       # cache detections
python src/detect.py --weights runs/mot17_yolo11s/weights/best.pt --name yolo11s_mot17
python src/run_benchmark.py         # every detector x tracker -> results/mot17_val_half.json
python src/track.py --mot_seq MOT17-09 --weights runs/mot17_yolo11s/weights/best.pt \
                    --out demo.mp4 --gif results/demo_MOT17-09.gif --max_frames 150
```

## Repository layout

```
slowtrack/sort.py         Kalman box track, IoU / GIoU / DIoU matching, SORT / BYTE tracker, appearance fusion
slowtrack/tracker.py      SlowTracker: life cycle in seconds, CMC, where_now() forecasts + margins, online feedback
slowtrack/margins.py      staleness margin schedule, online quantile tracking
slowtrack/cmc.py          camera-motion compensation (sparse optical flow + RANSAC similarity)
slowtrack/cli.py          `slowtrack demo`: simulate a slow, delayed detector on any video
src/mot.py                MOT17 sequences, half split, GT / public-detection loaders, MOT writer
src/detect.py             YOLO inference over the val halves (cached)
src/finetune_detector.py  YOLO11s fine-tuning on the MOT17 train halves
src/evaluate.py           motmetrics accumulation with distractor removal
src/run_benchmark.py      full detector x tracker table
src/track.py              visual demo (MP4 / GIF); --stride / --cmc for a slow loop on a moving camera
src/cmc.py                caches camera-motion transforms for the studies
src/framerate_study.py    processing-rate stress test: GT diagnostic, train-half tuning, sweep, figure
src/reid.py               embedders: ImageNet ResNet-18, DINOv2, cross-fold MOT17 ReID (train / embed)
src/appearance_study.py   appearance vs motion: threshold calibration, cue diagnostic, occlusion breakdown, sweep
src/latency_study.py      latency-aware forecasts and leave-one-sequence-out conformal safety margins
src/online_study.py       online ACI / quantile tracking with delayed feedback; exports the shipped schedule
src/make_slowtrack_gif.py README GIF
results/                  metrics tables, per-sequence results, MOT-format track files, demo GIF
results/framerate/        stress-test tables and figure
results/appearance/       appearance study tables and figure
results/latency/          conformal margin tables and figure
results/online/           online repair tables and figure
```

## Author
Hessam Kaveh — Research Fellow, Italian Institute of Technology (IIT)

## License

Released under the [MIT License](LICENSE).
