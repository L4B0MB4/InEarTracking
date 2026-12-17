# Headphone Detector

Uses your webcam to detect whether you're wearing in-ear headphones, per ear.
Lightweight: one Python file, only OpenCV + numpy plus two small models
(face: 230 KB, ear features: 14 MB), about 10 ms of work per check at the
default 8 checks/second.

## How it works

1. OpenCV's **YuNet** face detector finds your face plus your eyes, nose and
   mouth corners, also when you turn your head.
2. From those points a simple head model estimates where each ear is: eye
   distance gives the size, the eye line the tilt, the nose position the head
   turn. An ear turned away from the camera counts as hidden and keeps its
   last state.
3. A small pretrained image network (**MobileNetV2**) turns each ear patch
   into 1280 features, and each ear has its own small model, trained on
   **your** face, that decides "earbud" / "no earbud". Results are smoothed
   over time so they don't flicker.

## Setup (already done in this folder)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The face model `models/face_detection_yunet_2023mar.onnx` comes from
[OpenCV's model zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
(SHA-256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`).
The ear-feature model `models/image_classification_mobilenetv2_2022apr.onnx`
comes from the [same zoo](https://github.com/opencv/opencv_zoo/tree/main/models/image_classification_mobilenet)
(SHA-256 `c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5`).
On held-out live sessions it beat the older hand-made features
(right / left ear: 96.8% / 89.1% vs 89.7% / 85.6%).

**Check where the ear boxes land** (no model needed). Each yellow box should
sit on an ear, also when you turn your head:

```powershell
.\hd.bat preview
```

## Use

**1. Calibrate (about 2 minutes):**

```powershell
.\hd.bat calibrate --reset
```

It alternates three times: earbuds **in** → SPACE → follow the head-pose
prompt, then earbuds **out** → SPACE → same. Alternating matters: it stops the
model from learning things that just drift over time (light, posture, how your
hoodie sits) instead of the earbuds.

**2. Check it (about 1 minute):**

```powershell
.\hd.bat test
```

Walks you through: both in → only right → only left → none, and prints how
often each ear was right. It also saves those labelled crops in `data/tests/`.
Run `.\hd.bat train` afterwards: the model then **learns from every test
session too**, and first prints an honest score on your newest test, using a
model that hasn't seen it. So every `test` + `train` makes it a bit better.

**3. Run:**

```powershell
.\hd.bat run
```

The window shows the ear boxes (green = earbud, red = none), the per-ear
probability, and in the bottom corners the **exact patch each model sees**. If
an earbud isn't inside its patch, the model can't detect it. Press Q to quit.

**Lightest mode: no window, just log changes:**

```powershell
.\hd.bat run --no-preview --fps 3
```

**Do something on change** (`{state}` is `both`, `left`, `right`, `none` or `no face`):

```powershell
.\hd.bat run --no-preview --on-change "echo {state} >> log.txt"
```

## Posters, photos and other faces

It takes the biggest face and then sticks to it. Any other face visible at the
same time (a poster, a photo) is greyed out with a cross and never taken over
when you turn away. It waits for you instead. Another face only takes over if
it clearly moves while yours doesn't.

- **I**: it's following the wrong face → ignore that face permanently.
- **R**: clear that ignore list (`data/ignored_faces.json`).

## Improving accuracy

- Run `calibrate` again (without `--reset`) to **add** data: different lighting,
  time of day, seating position, or other earbuds.
- `.\hd.bat train` retrains from the saved crops, no new recording needed.
- Keep your face roughly frontal: the detector loses you when you turn far
  sideways, and after 2 s it reports `no face`.
- If left/right are swapped, add `--swap-sides`.
- Flickering? Raise `--smoothing` (e.g. 0.85). Wrong one way? Adjust
  `--threshold` (default 0.6; e.g. 0.7 makes "in" harder to trigger).
- **False "in" after changing clothes or what's behind you** (e.g. a dark
  blanket next to your ears)? Run `test` + `train` once in the new setting so
  the model learns it as "no earbud".
- Other camera: `--camera 1` (goes before the command: `hd --camera 1 run`).

## Privacy

Everything stays on this PC; nothing is uploaded. Calibration and `test` store
small, low-resolution crops of the areas around your ears (80×100 px) in
`data/` so the model can be retrained. Delete the `data/` folder to remove them.
Those crops are git-ignored.

The trained model `data/model.npz` **is** in the repository. It holds only
numbers (per ear: weights, averages and spreads over the 1280 image features),
no images. It was trained on one person's face and room, so it works best
there. Anyone else should run `calibrate --reset` to train their own.
