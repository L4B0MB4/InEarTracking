#!/usr/bin/env python3
"""
Headphone Detector - uses your webcam to tell whether you are wearing
in-ear headphones (earbuds).

How it works
  1. OpenCV's YuNet face detector finds your face plus 5 landmarks (eyes,
     nose tip, mouth corners). It keeps working when you turn your head.
  2. From the landmarks a simple head model estimates where each ear canal
     is - eye distance gives the scale, the eye line the tilt, and how far the
     nose sits off-centre the head turn. An ear turned away from the camera
     is treated as hidden.
  3. A small, head-aligned patch around each ear is turned into a feature
     vector (HOG shape features + colour / brightness statistics).
  4. One small logistic-regression model PER EAR, trained on your face during
     calibration (and every 'test' session), decides "earbud" / "no earbud".
  5. Results are smoothed over time so the state doesn't flicker.

Dependencies: opencv-python and numpy, plus the YuNet model file in models/.

Usage
  python headphone_detector.py calibrate --reset   # once (~2 min)
  python headphone_detector.py test                # guided accuracy check
  python headphone_detector.py train               # learn from tests too
  python headphone_detector.py run                 # live detection
  python headphone_detector.py run --no-preview --on-change "echo {state}"
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
CALIB_FILE = DATA_DIR / "calibration.npz"     # ear-area crops + labels
TEST_FILE = DATA_DIR / "live_test.npz"        # (older versions: single test file)
TESTS_DIR = DATA_DIR / "tests"               # labelled crops from each 'test'
MODEL_FILE = DATA_DIR / "model.npz"
ZONES_FILE = DATA_DIR / "ignored_faces.json"  # faces you told it to ignore
MODEL_VERSION = 4
ANCHOR = "yunet1"   # how ear crops are placed; data from other versions is skipped

FACE_MODEL = APP_DIR / "models" / "face_detection_yunet_2023mar.onnx"
# Optional, stronger ear features: MobileNetV2 (ImageNet) from the same zoo.
CNN_MODEL = APP_DIR / "models" / "image_classification_mobilenetv2_2022apr.onnx"
CNN_MODEL_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
                 "image_classification_mobilenet/"
                 "image_classification_mobilenetv2_2022apr.onnx")
CNN_W, CNN_H = 112, 128     # ear patch size fed to the network
# "hog" = hand-made shape/colour features, "cnn" = MobileNetV2 features.
# The trained model file remembers which one it was trained with.
# (On held-out live sessions: cnn 96.8% / 89.1% vs hog 89.7% / 85.6%,
# right / left ear.)
FEATURE_KIND = "cnn"
FACE_MODEL_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
                  "face_detection_yunet/face_detection_yunet_2023mar.onnx")

WINDOW = "Headphone Detector"
DETECT_WIDTH = 320          # face detection runs on a frame this wide (speed)

# ---- Head model -------------------------------------------------------------
# Distances are in units of the real eye distance "d", measured from the point
# between the eyes; x points sideways towards the ear, y down.
# (Measured on live snapshots: earbuds sat at ~1.0-1.25 d sideways and
# ~0.2-0.55 d below the eye line, and moved ~1.3x the nose offset on turns.)
EAR_X = 1.12         # ear canal: this far to the side (when facing the camera)
EAR_Y = 0.35         # ... and this far below the eye line
TURN_K = 1.5         # ears shift this many times the nose's sideways offset
NOSE_Z = 0.45        # nose tip depth in front of the eyes (for head turn / scale)
# An ear turned away from the camera beyond this counts as hidden and keeps
# its last state, per image side (0 = your right ear, 1 = your left ear).
# Measured on your live test: the right earbud vanished as soon as that ear
# turned away at all; the left one stayed visible up to ~20 deg.
HIDDEN_SIN = (0.05, 0.35)

# Context crop around each estimated ear canal (head-aligned, in d). It is
# saved during calibration / test and larger than the ear patch, so the patch
# can be re-tuned later without recording again.
CTX_W_D, CTX_H_D = 1.6, 2.0
CTX_W, CTX_H = 80, 100
# Ear patch inside the context: size and offset in d (dx > 0 = away from face).
# (A slightly smaller patch, a bit inward, includes less background beside the
# ear: on a session with a new background (dark blanket, no hoodie) it cut
# false "in" from 34% / 30% to 8% / 22%, right / left ear.)
EAR_W_D, EAR_H_D, EAR_DX, EAR_DY = 0.8, 0.9, -0.05, 0.0
PATCH_W, PATCH_H = 40, 48   # ear patch size fed to the features
# Probability needed to count an ear as "in" (with +-0.1 hysteresis). Finding
# earbuds is very reliable, so this leans towards fewer false "in" readings.
DEFAULT_THRESHOLD = 0.6

# Image-left side of a (non-mirrored) webcam frame is the user's right ear.
SIDE_NAMES = ("right", "left")

POSES = [
    "Look straight at the camera",
    "Turn your head slowly to YOUR left",
    "Turn your head slowly to YOUR right",
    "Tilt your head slightly up / down",
    "Tilt your head sideways a little",
    "Lean a bit closer, then back",
]

_HOG = cv2.HOGDescriptor((PATCH_W, PATCH_H), (16, 16), (8, 8), (8, 8), 9)
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


# --------------------------------------------------------------------------
# Camera
# --------------------------------------------------------------------------

def open_camera(index, width=640, height=480):
    cam = None
    if sys.platform == "win32":
        cam = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cam.isOpened():
            cam = None
    if cam is None:
        cam = cv2.VideoCapture(index)
    if not cam.isOpened():
        sys.exit(f"Could not open camera {index}. Try --camera 1, or close "
                 "other apps that are using the webcam.")
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cam


# --------------------------------------------------------------------------
# Face & ear geometry
# --------------------------------------------------------------------------

class Face:
    """A detected face in full-frame coordinates."""

    def __init__(self, vec):
        vec = np.asarray(vec, float)
        self.box = vec[:4]                  # x, y, w, h
        self.lm = vec[4:14].reshape(5, 2)   # eyes, nose tip, mouth corners

    def ears(self):
        """Per image side (0 = image-left = your right ear): dict with the
        ear canal position `c`, unit vectors `u` (sideways, pointing to
        image-right) and `v` (down), scale `d` and `visible`."""
        e0, e1 = sorted(self.lm[:2], key=lambda p: p[0])
        mid = (e0 + e1) / 2
        vec = e1 - e0
        dproj = max(float(np.linalg.norm(vec)), 1.0)
        u = vec / dproj
        v = np.array([-u[1], u[0]])
        off = float((self.lm[2] - mid) @ u)      # nose sideways offset (px)
        d = float(np.hypot(dproj, off / NOSE_Z))  # eye distance if facing camera
        sin_turn = off / NOSE_Z / d               # > 0: face turned to image-right
        out = []
        for side, sgn in ((0, -1), (1, 1)):
            x = sgn * EAR_X * dproj - TURN_K * off
            c = mid + x * u + EAR_Y * d * v
            # The image-right ear hides when the face turns to image-right.
            turn = sgn * sin_turn          # > 0: this ear turns away
            out.append({"c": c, "u": u, "v": v, "d": d, "turn": turn,
                        "visible": turn < HIDDEN_SIN[side]})
        return out


def warp_crop(img, center, u, v, w, h, out_w, out_h):
    """Crop an oriented rectangle (w x h px along u / v) around `center`."""
    ax = u * (w / out_w)
    ay = v * (h / out_h)
    origin = center - ax * (out_w / 2) - ay * (out_h / 2) + (ax + ay) * 0.5
    M = np.float32([[ax[0], ay[0], origin[0]], [ax[1], ay[1], origin[1]]])
    return cv2.warpAffine(img, M, (out_w, out_h),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def ear_in_frame(frame, ear, margin=0.3):
    H, W = frame.shape[:2]
    m = margin * ear["d"]
    x, y = ear["c"]
    return m <= x <= W - m and m <= y <= H - m


def context_crops(frame, face):
    """[context crop or None] for [image-left ear, image-right ear]; None if
    the ear is hidden behind the head or outside the frame."""
    out = []
    for ear in face.ears():
        if not ear["visible"] or not ear_in_frame(frame, ear):
            out.append(None)
            continue
        d = ear["d"]
        out.append(warp_crop(frame, ear["c"], ear["u"], ear["v"],
                             CTX_W_D * d, CTX_H_D * d, CTX_W, CTX_H))
    return out


def ear_patch_rect(side):
    """Ear patch rectangle inside a context crop (pixels): cx, cy, w, h."""
    sgn = -1 if side == 0 else 1
    cx = CTX_W / 2 + sgn * EAR_DX / CTX_W_D * CTX_W
    cy = CTX_H / 2 + EAR_DY / CTX_H_D * CTX_H
    return cx, cy, EAR_W_D / CTX_W_D * CTX_W, EAR_H_D / CTX_H_D * CTX_H


def ear_patch(ctx, side, jitter=0.0, rng=None, size=(PATCH_W, PATCH_H)):
    """Cut the ear patch out of a context crop (optionally jittered)."""
    cx, cy, w, h = ear_patch_rect(side)
    if jitter and rng is not None:
        dx, dy = rng.uniform(-jitter, jitter, 2) * (w, h)
        s = 1 + rng.uniform(-jitter, jitter)
        cx, cy, w, h = cx + dx, cy + dy, w * s, h * s
    return warp_crop(ctx, np.array([cx, cy]), np.array([1.0, 0.0]),
                     np.array([0.0, 1.0]), w, h, size[0], size[1])


def ear_patches(frame, face):
    """[ear patch or None] for [image-left ear, image-right ear]."""
    return [None if c is None else ear_patch(c, side)
            for side, c in enumerate(context_crops(frame, face))]


def ear_corners(face, side):
    """Corners of the ear patch in frame coordinates (for drawing)."""
    ear = face.ears()[side]
    d, u, v = ear["d"], ear["u"], ear["v"]
    sgn = -1 if side == 0 else 1
    c = ear["c"] + sgn * EAR_DX * d * u + EAR_DY * d * v
    hw, hh = EAR_W_D * d / 2, EAR_H_D * d / 2
    return np.array([c - hw * u - hh * v, c + hw * u - hh * v,
                     c + hw * u + hh * v, c - hw * u + hh * v])


# --------------------------------------------------------------------------
# Face tracking
# --------------------------------------------------------------------------

class _Blob:
    """One face seen in the image over time (yours, or a poster's)."""

    def __init__(self, f, now):
        self.box = f[:4]              # latest raw box (small-frame coords)
        self.vec = f                  # latest raw box + landmarks
        self.smooth = f.copy()        # smoothed box + landmarks for output
        self.last_seen = now
        self.motion_times = deque(maxlen=60)
        self.centers = deque(maxlen=60)   # (time, cx, cy)
        self.fresh = True             # detected in the current frame
        self.bystander = False        # was visible while we were following you

    def area(self):
        return self.box[2] * self.box[3]

    def active(self, now, window=3.0, span=1.5, shift=0.02):
        """Clearly moving: the face region changed repeatedly, spread over
        >= `span` seconds, AND the face box itself shifted. Camera refocusing
        or exposure changes alter a poster's pixels, but never move its box.
        The shift compares the average position in the first and second half
        of the window, which cancels the detector's random jitter."""
        ts = [t for t in self.motion_times if now - t <= window]
        if len(ts) < 3 or ts[-1] - ts[0] < span:
            return False
        pts = [(t, x, y) for t, x, y in self.centers if now - t <= window]
        mid = now - window / 2
        a = np.array([(x, y) for t, x, y in pts if t < mid])
        b = np.array([(x, y) for t, x, y in pts if t >= mid])
        if len(a) < 2 or len(b) < 2:
            return False
        return np.linalg.norm(a.mean(0) - b.mean(0)) >= shift * self.box[2]


class FaceTracker:
    """Follows YOUR face and never jumps to a poster / photo.

    - At the start it takes the biggest face.
    - Any other face that is visible while it follows you is a "bystander"
      (poster, photo, ...). When you turn away, it waits for you instead of
      jumping to a bystander.
    - A bystander only takes over if it clearly moves (its box shifts over
      1.5+ s) while the followed face doesn't - posters can't do that.
    - Press I in the window to permanently ignore the face it follows,
      R to clear that list.
    """

    LOST_AFTER = 0.4          # s without a detection -> report no face
    FORGET_TARGET = 3.0       # s after which your vanished face is forgotten
    FORGET_OTHER = 60.0       # bystanders are remembered much longer
    MOTION_MIN = 0.012        # fraction of changed pixels that counts as change
    MIN_SCORE = 0.6           # YuNet confidence needed

    def __init__(self, zones_file=None):
        if not FACE_MODEL.exists() or FACE_MODEL.stat().st_size < 100_000:
            sys.exit(f"Face model missing: {FACE_MODEL}\nDownload it from\n"
                     f"  {FACE_MODEL_URL}\ninto the models/ folder.")
        self.detector = cv2.FaceDetectorYN.create(
            str(FACE_MODEL), "", (DETECT_WIDTH, 240), self.MIN_SCORE, 0.3, 20)
        self._input_size = (DETECT_WIDTH, 240)
        self.zones_file = Path(zones_file) if zones_file else ZONES_FILE
        self.zones = self._load_zones()     # boxes as fractions of the frame
        self.blobs = []
        self.target = None
        self.face = None                    # your Face (full-frame coords)
        self.box = None                     # its box, for convenience
        self.fresh = False                  # True if your face was seen this frame
        self.ignored = []                   # other faces, drawn greyed out
        self.short_hist = deque(maxlen=12)  # (t, gray frame) every >= 0.1 s
        self._size = None

    # ---- detection ----------------------------------------------------------

    def detect(self, small_bgr):
        """[box + 5 landmarks] rows (small-frame coords), biggest first."""
        h, w = small_bgr.shape[:2]
        if (w, h) != self._input_size:
            self.detector.setInputSize((w, h))
            self._input_size = (w, h)
        _, faces = self.detector.detect(small_bgr)
        if faces is None:
            return []
        rows = [np.array(f[:14], float) for f in faces if f[14] >= self.MIN_SCORE]
        return sorted(rows, key=lambda f: -f[2] * f[3])

    # ---- ignore list (manual) ------------------------------------------------

    def _load_zones(self):
        try:
            return [np.array(z, float) for z in json.loads(self.zones_file.read_text())]
        except (OSError, ValueError):
            return []

    def _save_zones(self):
        try:
            self.zones_file.parent.mkdir(exist_ok=True)
            self.zones_file.write_text(
                json.dumps([z.round(4).tolist() for z in self.zones]))
        except OSError:
            pass

    def _zone_index(self, f):
        W, H = self._size
        for i, z in enumerate(self.zones):
            zb = z * (W, H, W, H)
            dist = np.linalg.norm((f[:2] + f[2:4] / 2) - (zb[:2] + zb[2:] / 2))
            if dist < 0.2 * zb[2] and 0.75 < f[2] / zb[2] < 1.33:
                return i
        return None

    def ignore_current(self):
        if self.target is None or self._size is None:
            return
        W, H = self._size
        f = self.target.box
        self.zones.append(np.array([f[0] / W, f[1] / H, f[2] / W, f[3] / H]))
        self._save_zones()
        self.blobs.remove(self.target)
        self.target = None
        self.face = self.box = None
        for b in self.blobs:          # the remaining faces get a fresh chance
            b.bystander = False
        print("Ignoring that face from now on. Press R in the window to reset.",
              flush=True)

    def clear_zones(self):
        self.zones = []
        self._save_zones()
        print("Ignored faces reset.", flush=True)

    # ---- motion -------------------------------------------------------------

    @staticmethod
    def _near(f, ref):
        fc = f[:2] + f[2:4] / 2
        rc = ref[:2] + ref[2:4] / 2
        return (np.linalg.norm(fc - rc) < 0.6 * ref[2]
                and 0.6 < f[2] / ref[2] < 1.6)

    @staticmethod
    def _refs(hist, raw, now, lo, hi):
        """Older frames lo..hi seconds back, with their camera-noise level."""
        cur = raw.astype(np.float32)
        out = []
        for t, old in hist:
            if lo <= now - t <= hi and old.shape == raw.shape:
                full = (cur - old)[::4, ::4]
                noise = 1.4826 * float(np.median(np.abs(full - np.median(full))))
                out.append((old, noise))
        return out

    def _changed(self, f, raw, refs):
        """Did the face region visibly change? Brightness and contrast are
        normalised first, so auto-exposure alone does not count."""
        H, W = raw.shape
        x0, y0 = max(int(f[0]), 0), max(int(f[1]), 0)
        x1, y1 = min(int(f[0] + f[2]), W), min(int(f[1] + f[3]), H)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return False
        cur = raw[y0:y1, x0:x1].astype(np.float32)
        cs = cur.std() + 2.0
        cn = (cur - cur.mean()) / cs * 40
        for old, noise in refs:
            o = old[y0:y1, x0:x1].astype(np.float32)
            on = (o - o.mean()) / (o.std() + 2.0) * 40
            thr = max(10.0, 5 * noise * 40 / cs)
            if (np.abs(cn - on) > thr).mean() >= self.MOTION_MIN:
                return True
        return False

    # ---- main ---------------------------------------------------------------

    def update(self, frame, now=None):
        """Feed a BGR frame; returns your Face (or None)."""
        now = time.monotonic() if now is None else now
        h, w = frame.shape[:2]
        scale = DETECT_WIDTH / w
        small = cv2.resize(frame, (DETECT_WIDTH, int(round(h * scale))),
                           interpolation=cv2.INTER_AREA)
        raw = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self._size = (raw.shape[1], raw.shape[0])
        cands = self.detect(small)
        refs = self._refs(self.short_hist, raw, now, 0.2, 1.0)

        for b in self.blobs:
            b.fresh = False
        ignored = []
        for f in cands:
            near = [b for b in self.blobs if not b.fresh and self._near(f, b.box)]
            if self._zone_index(f) is not None and self.target not in near:
                ignored.append(f[:4])        # on your ignore list
                continue
            if near:
                b = min(near, key=lambda b: np.linalg.norm(f[:2] - b.box[:2]))
                b.box, b.vec = f[:4], f
                b.smooth = 0.5 * b.smooth + 0.5 * f
            else:
                b = _Blob(f, now)
                self.blobs.append(b)
            b.last_seen = now
            b.fresh = True
            b.centers.append((now, f[0] + f[2] / 2, f[1] + f[3] / 2))
            if self._changed(f, raw, refs):
                b.motion_times.append(now)

        self.blobs = [b for b in self.blobs if now - b.last_seen <= (
            self.FORGET_TARGET if b is self.target else self.FORGET_OTHER)]
        if self.target not in self.blobs:
            self.target = None

        t = self.target
        if t is not None and t.fresh:
            # Everything else visible right now is a bystander.
            for b in self.blobs:
                if b is not t and b.fresh:
                    b.bystander = True

        if t is not None:
            best = None
            for o in self.blobs:
                if o is t or not o.fresh:
                    continue
                if t.fresh:
                    # A clearly moving face beats a motionless one of similar
                    # size (fixes a lock on a poster at start-up).
                    take = (o.active(now) and not t.active(now)
                            and o.area() >= 0.6 * t.area())
                else:
                    # You're out of view: only a face that wasn't sitting
                    # there all along (or that clearly moves) may take over.
                    take = (now - t.last_seen > self.LOST_AFTER
                            and (not o.bystander or o.active(now)))
                if take and (best is None or o.area() > best.area()):
                    best = o
            if best is not None:
                t.bystander = True
                best.bystander = False
                self.target = best
        else:
            pool = [b for b in self.blobs
                    if b.fresh and (not b.bystander or b.active(now))]
            if pool:
                self.target = max(pool, key=_Blob.area)

        t = self.target
        self.fresh = t is not None and t.fresh
        if t is not None and now - t.last_seen <= self.LOST_AFTER:
            self.face = Face(t.smooth / scale)
            self.box = self.face.box
        else:
            self.face = self.box = None
        self.ignored = [f / scale for f in ignored] + [
            b.box / scale for b in self.blobs if b.fresh and b is not t]

        if not self.short_hist or now - self.short_hist[-1][0] >= 0.1:
            self.short_hist.append((now, raw))
        return self.face


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------

def features(patch):
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    hog = _HOG.compute(_CLAHE.apply(gray)).ravel()

    # Coarse 2x3 grid of colour statistics: earbuds are usually a white or
    # black blob that stands out from skin and hair.
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(np.float32)
    v_all = hsv[..., 2]
    v_rel = (v_all - v_all.mean()) / (v_all.std() + 1.0)
    grid = []
    rows = np.array_split(np.arange(PATCH_H), 3)
    cols = np.array_split(np.arange(PATCH_W), 2)
    for r in rows:
        for c in cols:
            cell = hsv[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
            rel = v_rel[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
            s, v = cell[..., 1], cell[..., 2]
            grid += [
                s.mean() / 255, s.std() / 255, v.mean() / 255, v.std() / 255,
                ((s < 50) & (v > 170)).mean(),       # white-ish pixels
                (v < 60).mean(),                     # very dark pixels
                (rel > 1.5).mean(), (rel < -1.5).mean(),  # local outliers
            ]
    return np.concatenate([hog, np.array(grid, np.float32)]).astype(np.float32)


def augment(patch, rng):
    """Random brightness / contrast change, for lighting robustness."""
    gain = rng.uniform(0.7, 1.3)
    bias = rng.uniform(-25, 25)
    return np.clip(patch.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)


_cnn = None
_CNN_MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
_CNN_STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)


def cnn_embed(patch):
    """1280 MobileNetV2 features (global-average-pooled, before the
    ImageNet classifier) for one BGR patch."""
    global _cnn
    if _cnn is None:
        if not CNN_MODEL.exists() or CNN_MODEL.stat().st_size < 1_000_000:
            sys.exit(f"Feature model missing: {CNN_MODEL}\nDownload it from\n"
                     f"  {CNN_MODEL_URL}\ninto the models/ folder.")
        net = cv2.dnn.readNetFromONNX(str(CNN_MODEL))
        pool = [n for n in net.getLayerNames() if "GlobalAveragePool" in n][-1]
        _cnn = (net, pool)
    net, pool = _cnn
    blob = cv2.dnn.blobFromImage(patch, 1 / 255.0, (CNN_W, CNN_H), swapRB=True)
    net.setInput((blob - _CNN_MEAN) / _CNN_STD)
    return net.forward(pool).reshape(-1).astype(np.float32)


def make_features(ctx, side, jitter=0.0, rng=None, light=False, kind=None):
    """Feature vector for one ear, from its context crop."""
    kind = kind or FEATURE_KIND
    size = (PATCH_W, PATCH_H) if kind == "hog" else (CNN_W, CNN_H)
    patch = ear_patch(ctx, side, jitter, rng, size)
    if light:
        patch = augment(patch, rng)
    return features(patch) if kind == "hog" else cnn_embed(patch)


# --------------------------------------------------------------------------
# Classifier: L2-regularised logistic regression in plain numpy
# --------------------------------------------------------------------------

class Model:
    def __init__(self, mean, std, w, b):
        self.mean, self.std, self.w, self.b = mean, std, w, float(b)

    def prob(self, x):
        z = ((x - self.mean) / self.std) @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    @classmethod
    def train(cls, X, y, l2=0.1, iters=400, lr=0.05):
        mean = X.mean(0)
        std = X.std(0) + 1e-3
        Xs = (X - mean) / std
        n, d = Xs.shape
        pos = max(y.sum(), 1)
        neg = max(n - y.sum(), 1)
        sw = np.where(y == 1, n / (2 * pos), n / (2 * neg))  # balance classes
        w = np.zeros(d)
        b = 0.0
        mw, vw = np.zeros(d), np.zeros(d)
        mb = vb = 0.0
        b1, b2, eps = 0.9, 0.999, 1e-8
        for t in range(1, iters + 1):
            p = 1 / (1 + np.exp(-np.clip(Xs @ w + b, -30, 30)))
            g = (p - y) * sw / n
            gw = Xs.T @ g + l2 * w
            gb = g.sum()
            mw = b1 * mw + (1 - b1) * gw
            vw = b2 * vw + (1 - b2) * gw ** 2
            mb = b1 * mb + (1 - b1) * gb
            vb = b2 * vb + (1 - b2) * gb ** 2
            w = w - lr * (mw / (1 - b1 ** t)) / (np.sqrt(vw / (1 - b2 ** t)) + eps)
            b = b - lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)
        return cls(mean, std, w, b)


def balanced_acc(p, y):
    t = y == 1
    return 0.5 * ((p[t] > 0.5).mean() + (p[~t] <= 0.5).mean())


def fit_side(ctxs, y, frame_ids, side, rng, copies=2):
    """Train one ear's model; picks regularisation on held-out frames."""
    X = np.array([make_features(c, side) for c in ctxs])
    # Extra training copies: slightly shifted/scaled ear patch (landmarks
    # jitter) with random brightness/contrast.
    Xa = np.array([make_features(c, side, 0.08, rng, light=True)
                   for c in ctxs for _ in range(copies)])
    # Hold out every 5th block of 6 frames. Copies of a frame always land on
    # the same side of the split, so the score is honest.
    test = (frame_ids // 6) % 5 == 4
    if not test.any() or len(np.unique(y[test])) < 2:
        test = (np.arange(len(y)) % 5) == 4
    ya = np.repeat(y, copies)

    def train(idx, l2):
        rep = np.repeat(idx, copies)          # same frames' extra copies
        return Model.train(np.concatenate([X[idx], Xa[rep]]),
                           np.concatenate([y[idx], ya[rep]]), l2)

    best = None
    for l2 in (0.01, 0.03, 0.1, 0.3, 1.0):
        acc = balanced_acc(train(~test, l2).prob(X[test]), y[test])
        if best is None or acc > best[0]:
            best = (acc, l2)
    return train(np.ones(len(y), bool), best[1]), best[0]


def save_models(models):
    d = {"version": MODEL_VERSION, "kind": FEATURE_KIND}
    for s, m in enumerate(models):
        d.update({f"s{s}_mean": m.mean, f"s{s}_std": m.std,
                  f"s{s}_w": m.w, f"s{s}_b": m.b})
    np.savez(MODEL_FILE, **d)


def load_models():
    if not MODEL_FILE.exists():
        sys.exit("No model yet. Run 'python headphone_detector.py calibrate' first.")
    d = np.load(MODEL_FILE)
    if "version" not in d or int(d["version"]) != MODEL_VERSION:
        sys.exit("The saved model is from an older version. Please run "
                 "'python headphone_detector.py calibrate --reset' once.")
    global FEATURE_KIND
    FEATURE_KIND = str(d["kind"]) if "kind" in d else "hog"
    return [Model(d[f"s{s}_mean"], d[f"s{s}_std"], d[f"s{s}_w"], d[f"s{s}_b"])
            for s in (0, 1)]


def _compatible(d):
    return ("ctx" in d and "anchor" in d and str(d["anchor"]) == ANCHOR
            and d["ctx"].shape[1:] == (CTX_H, CTX_W, 3))


def load_calibration():
    """Calibration data, or None if missing / from an older version."""
    if not CALIB_FILE.exists():
        return None
    d = dict(np.load(CALIB_FILE))
    return d if _compatible(d) else None


def load_test_sessions():
    """Saved 'test' sessions (labelled crops) of this version, oldest first."""
    if TEST_FILE.exists():   # an even older version kept just one file
        TESTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.fromtimestamp(TEST_FILE.stat().st_mtime)
        TEST_FILE.rename(TESTS_DIR / f"test_{stamp:%Y%m%d_%H%M%S}.npz")
    sessions = []
    for p in sorted(TESTS_DIR.glob("test_*.npz")) if TESTS_DIR.exists() else []:
        d = dict(np.load(p))
        if _compatible(d):
            sessions.append((p.stem, d))
    return sessions


def hidden_limit(side):
    """Per-crop hidden threshold for an array of sides."""
    return np.where(np.asarray(side) == 0, HIDDEN_SIN[0], HIDDEN_SIN[1])


def _source(d, label_key):
    """(ctx, label, side, frame, turn) from a calibration / test dict."""
    n = len(d["side"])
    turn = d["turn"] if "turn" in d else np.full(n, np.nan, np.float32)
    return d["ctx"], d[label_key], d["side"], d["frame"], turn


def _combine(sources):
    """Stack sessions; frame ids are offset per session so held-out blocks
    never mix sessions. Crops of an ear that was turned away (beyond the
    current HIDDEN_SIN) are dropped - their patch shows cheek, not ear."""
    parts = {"ctx": [], "y": [], "side": [], "frame": []}
    offset = 0
    for ctx, y, side, frame, turn in sources:
        keep = ~(turn >= hidden_limit(side))   # unknown turn (NaN) is kept
        parts["ctx"].append(ctx[keep])
        parts["y"].append(y[keep].astype(float))
        parts["side"].append(side[keep])
        parts["frame"].append(frame[keep].astype(np.int64) + offset)
        offset += int(frame.max()) + 1000
    return {k: np.concatenate(v) for k, v in parts.items()}


def _train_models(data, verbose):
    rng = np.random.default_rng(0)
    models = []
    for s in (0, 1):
        m = data["side"] == s
        model, acc = fit_side(data["ctx"][m], data["y"][m], data["frame"][m], s, rng)
        models.append(model)
        if verbose:
            n_in = int(data["y"][m].sum())
            print(f"  your {SIDE_NAMES[s]:5s} ear: held-out accuracy {acc * 100:5.1f}%  "
                  f"({n_in} with / {int(m.sum()) - n_in} without earbud)")
            if acc < 0.9:
                print("    -> lowish. Check that the box covers that ear, "
                      "and/or run 'calibrate' / 'test' again to add more data.")
    return models


def score_session(models, d, indent="    "):
    """Per-ear accuracy on one test session, also per test step."""
    for s in (0, 1):
        m = d["side"] == s
        if "turn" in d:
            m &= ~(d["turn"] >= HIDDEN_SIN[s])
        if not m.any():
            continue
        p = np.array([models[s].prob(make_features(c, s)) for c in d["ctx"][m]])
        ok = (p > DEFAULT_THRESHOLD) == (d["truth"][m] == 1)
        steps = ""
        if "phase" in d:
            ph = d["phase"][m]
            steps = "   (steps: " + " / ".join(
                f"{ok[ph == k].mean() * 100:.0f}%" for k in np.unique(ph)) + ")"
        print(f"{indent}your {SIDE_NAMES[s]:5s} ear: {ok.mean() * 100:5.1f}% of frames correct{steps}")


def train_from_file():
    calib = load_calibration()
    if calib is None:
        sys.exit("No calibration data for this version. Run 'calibrate --reset'.")
    sessions = load_test_sessions()
    sources = [_source(calib, "y")] + [_source(d, "truth") for _, d in sessions]
    print(f"Training on your calibration + {len(sessions)} live test session(s)...")
    if sessions:
        # Honest check: a model trained WITHOUT the newest test, scored on it.
        print(f"  check on your newest live test ({sessions[-1][0]}), "
              "with a model that has not seen it:")
        score_session(_train_models(_combine(sources[:-1]), False), sessions[-1][1])
        print("  final model (learns from everything):")
    models = _train_models(_combine(sources), True)
    save_models(models)
    print(f"Model saved to {MODEL_FILE}")


# --------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------

QUIT_KEYS = (ord("q"), 27)
GREY = (200, 200, 200)


def put_text(img, text, org, color=(255, 255, 255), scale=0.6):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4,
                cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1,
                cv2.LINE_AA)


def draw_ignored(frame, tracker):
    """Grey box with a cross over other faces (posters, photos)."""
    for f in tracker.ignored:
        x, y, w, h = (int(v) for v in f[:4])
        cv2.rectangle(frame, (x, y), (x + w, y + h), (128, 128, 128), 1)
        cv2.line(frame, (x, y), (x + w, y + h), (128, 128, 128), 1)
        cv2.line(frame, (x + w, y), (x, y + h), (128, 128, 128), 1)


def help_line(view, y):
    put_text(view, "I: ignore wrong face   R: reset ignored   Q: quit",
             (10, y), (200, 200, 200), 0.45)


def read_key(tracker):
    """Poll the window; handles I / R and returns the key code."""
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("i"), ord("I")):
        tracker.ignore_current()
    elif key in (ord("r"), ord("R")):
        tracker.clear_zones()
    return key


def draw_face(frame, face, colors=(GREY, GREY)):
    """Face box, landmarks and the (head-aligned) ear patches. Hidden ears
    are drawn dashed-thin."""
    if face is None:
        return
    x, y, w, h = face.box.astype(int)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 160, 0), 1)
    for p in face.lm:
        cv2.circle(frame, (int(p[0]), int(p[1])), 2, (255, 160, 0), -1)
    ears = face.ears()
    for side, color in enumerate(colors):
        pts = ear_corners(face, side).astype(np.int32)
        cv2.polylines(frame, [pts], True, color if ears[side]["visible"]
                      else (128, 128, 128), 2 if ears[side]["visible"] else 1)


def show_crops(view, crops, colors):
    """Paste enlarged ear patches (what the model sees) into the bottom
    corners of the mirrored view."""
    scale = 3
    ch, cw = PATCH_H * scale, PATCH_W * scale
    H, W = view.shape[:2]
    y0 = H - ch - 35
    # Mirrored view: image-left ear (side 0) appears on the screen's right.
    for side, x0 in ((1, 10), (0, W - cw - 10)):
        crop = crops[side]
        if crop is None or y0 < 0:
            continue
        big = cv2.resize(cv2.flip(crop, 1), (cw, ch), interpolation=cv2.INTER_NEAREST)
        view[y0:y0 + ch, x0:x0 + cw] = big
        cv2.rectangle(view, (x0 - 1, y0 - 1), (x0 + cw, y0 + ch), colors[side], 2)


def window_closed():
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def cmd_calibrate(args):
    DATA_DIR.mkdir(exist_ok=True)
    old = None if args.reset else load_calibration()
    if CALIB_FILE.exists() and not args.reset and old is None:
        print("Old calibration data is from an earlier version - starting fresh.")
    frame_no = int(old["frame"].max()) + 20 if old is not None else 0

    cam = open_camera(args.camera)
    tracker = FaceTracker()
    ctxs, labels, sides, frame_ids, turns = [], [], [], [], []

    # Alternate IN / OUT several times, so that slow changes (light, posture,
    # how your hoodie sits) can't be mistaken for "earbud".
    segments = []
    for r in range(args.rounds):
        poses = (POSES[(2 * r) % len(POSES)], POSES[(2 * r + 1) % len(POSES)])
        segments.append((1, "Put BOTH earbuds IN", poses))
        segments.append((0, "Take BOTH earbuds OUT", poses))

    cv2.namedWindow(WINDOW)
    try:
        for k, (label, instruction, poses) in enumerate(segments, 1):
            step = f"Step {k}/{len(segments)}: "
            # Wait for SPACE.
            while True:
                ok, frame = cam.read()
                if not ok:
                    sys.exit("Camera stopped delivering frames.")
                face = tracker.update(frame)
                draw_ignored(frame, tracker)
                draw_face(frame, face)
                view = cv2.flip(frame, 1)
                put_text(view, step + instruction, (10, 25), (0, 255, 255))
                put_text(view, "then press SPACE (Q to quit)", (10, 50))
                if face is not None:
                    show_crops(view, ear_patches(frame, face), [GREY] * 2)
                else:
                    put_text(view, "No face found - face the camera",
                             (10, 75), (0, 0, 255))
                help_line(view, 97)
                cv2.imshow(WINDOW, view)
                key = read_key(tracker)
                if key in QUIT_KEYS or window_closed():
                    print("Calibration cancelled.")
                    return
                if key == ord(" ") and face is not None:
                    break

            # Record.
            done = 0
            tick = 0
            color = (0, 255, 0) if label else (0, 0, 255)
            while done < args.samples:
                ok, frame = cam.read()
                if not ok:
                    sys.exit("Camera stopped delivering frames.")
                tick += 1
                face = tracker.update(frame)
                # Only record frames where your face was really detected now.
                if face is not None and tracker.fresh and tick % 2 == 0:
                    got = False
                    ears_now = face.ears()
                    for side, c in enumerate(context_crops(frame, face)):
                        if c is not None:      # hidden ears are skipped
                            ctxs.append(c)
                            labels.append(label)
                            sides.append(side)
                            frame_ids.append(frame_no)
                            turns.append(ears_now[side]["turn"])
                            got = True
                    if got:
                        done += 1
                        frame_no += 1
                draw_ignored(frame, tracker)
                draw_face(frame, face, (color, color))
                view = cv2.flip(frame, 1)
                pose = poses[0] if done < args.samples // 2 else poses[1]
                put_text(view, f"{step}recording {done}/{args.samples}", (10, 25), color)
                put_text(view, pose, (10, 52), (0, 255, 255), 0.7)
                if face is None or not tracker.fresh:
                    put_text(view, "Lost you - turn back a little (paused)",
                             (10, 80), (0, 0, 255))
                help_line(view, 102)
                cv2.imshow(WINDOW, view)
                if read_key(tracker) in QUIT_KEYS or window_closed():
                    print("Calibration cancelled.")
                    return
            frame_no += 20   # gap so held-out blocks don't straddle segments
    finally:
        cam.release()
        cv2.destroyAllWindows()

    new = {
        "ctx": np.array(ctxs, np.uint8),
        "y": np.array(labels, np.uint8),
        "side": np.array(sides, np.uint8),
        "frame": np.array(frame_ids, np.int32),
        "turn": np.array(turns, np.float32),
    }
    if old is not None:
        if "turn" not in old:
            old["turn"] = np.full(len(old["side"]), np.nan, np.float32)
        new = {k: np.concatenate([old[k], new[k]]) for k in new}
        print("Added to existing calibration data (use --reset to start over).")
    np.savez_compressed(CALIB_FILE, anchor=ANCHOR, **new)
    print(f"Saved {len(new['y'])} ear crops to {CALIB_FILE}")
    train_from_file()
    print("Done! Check it with:  python headphone_detector.py test")


def cmd_train(args):
    train_from_file()


def describe(on_user_left, on_user_right):
    if on_user_left and on_user_right:
        return "both"
    if on_user_left:
        return "left"
    if on_user_right:
        return "right"
    return "none"


class EarState:
    """Smoothed probability + hysteresis for both ears."""

    def __init__(self, smoothing=0.7, threshold=DEFAULT_THRESHOLD):
        self.smoothing, self.threshold = smoothing, threshold
        self.reset()

    def reset(self):
        self.ema = [None, None]
        self.on = [False, False]

    def update(self, side, p):
        e = self.ema[side]
        e = p if e is None else self.smoothing * e + (1 - self.smoothing) * p
        self.ema[side] = e
        if e > self.threshold + 0.1:
            self.on[side] = True
        elif e < self.threshold - 0.1:
            self.on[side] = False


def cmd_run(args):
    models = load_models()
    cam = open_camera(args.camera)
    tracker = FaceTracker()
    names = SIDE_NAMES[::-1] if args.swap_sides else SIDE_NAMES
    ears = EarState(args.smoothing, args.threshold)
    state = None
    last_face = time.monotonic()
    last_proc = 0.0
    period = 1.0 / args.fps
    if args.preview:
        cv2.namedWindow(WINDOW)
    print("Running - press Q in the window (or Ctrl+C) to stop.")

    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                time.sleep(0.2)
                continue
            now = time.monotonic()
            if now - last_proc < period:
                if args.preview:
                    if read_key(tracker) in QUIT_KEYS or window_closed():
                        break
                continue
            last_proc = now

            face = tracker.update(frame)
            crops = [None, None]
            if face is not None:
                last_face = now
                if tracker.fresh:
                    # A hidden ear keeps its last state.
                    for side, c in enumerate(context_crops(frame, face)):
                        if c is not None:
                            crops[side] = ear_patch(c, side)
                            ears.update(side, float(models[side].prob(
                                make_features(c, side))))
                by_name = dict(zip(names, ears.on))
                new_state = describe(by_name["left"], by_name["right"])
            elif now - last_face > args.hold:
                new_state = "no face"
                ears.reset()
            else:
                new_state = state  # briefly lost the face: keep last state

            if new_state is not None and new_state != state:
                state = new_state
                stamp = datetime.now().strftime("%H:%M:%S")
                print(f"[{stamp}] headphones: {state}", flush=True)
                if args.on_change:
                    cmd = args.on_change.replace("{state}", shlex.quote(state)
                                                 if os.name != "nt" else state)
                    subprocess.Popen(cmd, shell=True)

            if args.preview:
                colors = [((0, 255, 0) if o else (0, 0, 255)) for o in ears.on]
                draw_ignored(frame, tracker)
                draw_face(frame, face, colors)
                view = cv2.flip(frame, 1)
                color = {"none": (0, 0, 255), "no face": (160, 160, 160)}.get(
                    state, (0, 255, 0))
                put_text(view, f"Headphones: {state or '...'}", (10, 30), color, 0.8)
                show_crops(view, crops, colors)
                help_line(view, 55)
                for side, x in ((1, 10), (0, view.shape[1] - 160)):
                    if ears.ema[side] is not None:
                        put_text(view, f"{names[side]} ear: {ears.ema[side] * 100:3.0f}%",
                                 (x, view.shape[0] - 12))
                cv2.imshow(WINDOW, view)
                if read_key(tracker) in QUIT_KEYS or window_closed():
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        cv2.destroyAllWindows()


TEST_PHASES = [
    # (instruction, earbud in your RIGHT ear?, in your LEFT ear?)
    ("Put BOTH earbuds in", True, True),
    ("Take the LEFT one out (right stays in)", True, False),
    ("Put LEFT in, take RIGHT out", False, True),
    ("Take BOTH out", False, False),
]
TEST_MOVES = ["look straight", "turn slowly to YOUR left",
              "turn slowly to YOUR right", "tilt / nod a little"]


def cmd_test(args):
    """Guided live check: tells you what to wear, then scores each ear while
    you move your head the way you normally would."""
    models = load_models()
    cam = open_camera(args.camera)
    tracker = FaceTracker()
    names = SIDE_NAMES[::-1] if args.swap_sides else SIDE_NAMES
    snap_dir = Path(args.snapshots) if args.snapshots else None
    if snap_dir:
        snap_dir.mkdir(parents=True, exist_ok=True)
    rec = {"ctx": [], "side": [], "truth": [], "phase": [], "frame": [], "turn": []}
    frame_no = 0
    results = []
    cv2.namedWindow(WINDOW)
    print("Live test - follow the instructions in the window.")
    try:
        for n, (instruction, want_r, want_l) in enumerate(TEST_PHASES, 1):
            want = {"right": want_r, "left": want_l}
            ears = EarState()
            raw_ok, scored, state_ok, state_n = [0, 0], [0, 0], [0, 0], [0, 0]
            frames = faced = 0
            snaps = 0
            t0 = time.monotonic()
            while True:
                ok, frame = cam.read()
                if not ok:
                    continue
                el = time.monotonic() - t0
                if el > args.prep + args.seconds:
                    break
                scoring = el >= args.prep
                face = tracker.update(frame)
                crops = [None, None]
                if scoring:
                    frames += 1
                if face is not None and tracker.fresh:
                    if scoring:
                        faced += 1
                    ears_now = face.ears()
                    for side, c in enumerate(context_crops(frame, face)):
                        if c is None:
                            continue
                        crops[side] = ear_patch(c, side)
                        p = float(models[side].prob(make_features(c, side)))
                        ears.update(side, p)
                        if scoring:
                            truth = want[names[side]]
                            scored[side] += 1
                            raw_ok[side] += (p > DEFAULT_THRESHOLD) == truth
                            if el >= args.prep + 1.5:   # let smoothing settle
                                state_ok[side] += ears.on[side] == truth
                                state_n[side] += 1
                            if frame_no % 2 == 0:   # every 2nd frame is plenty
                                rec["ctx"].append(c)
                                rec["side"].append(side)
                                rec["truth"].append(int(truth))
                                rec["phase"].append(n)
                                rec["frame"].append(frame_no)
                                rec["turn"].append(ears_now[side]["turn"])
                    frame_no += 1
                colors = [((0, 255, 0) if o else (0, 0, 255)) for o in ears.on]
                draw_ignored(frame, tracker)
                draw_face(frame, face, colors)
                view = cv2.flip(frame, 1)
                if scoring:
                    move = TEST_MOVES[int((el - args.prep) / 2.5) % len(TEST_MOVES)]
                    put_text(view, f"Test {n}/{len(TEST_PHASES)}: "
                             f"{args.prep + args.seconds - el:4.1f}s left", (10, 25), (0, 255, 0))
                    put_text(view, f"Now: {move}", (10, 52), (0, 255, 255), 0.7)
                else:
                    put_text(view, f"Next ({n}/{len(TEST_PHASES)}): {instruction}",
                             (10, 25), (0, 255, 255), 0.65)
                    put_text(view, f"starting in {args.prep - el:3.1f}s", (10, 52))
                show_crops(view, crops, colors)
                for side, x in ((1, 10), (0, view.shape[1] - 160)):
                    if ears.ema[side] is not None:
                        put_text(view, f"{names[side]} ear: {ears.ema[side] * 100:3.0f}%",
                                 (x, view.shape[0] - 12))
                help_line(view, 77)
                cv2.imshow(WINDOW, view)
                # Two snapshots per step (different head positions).
                if snap_dir and scoring and snaps < 2 and el > args.prep + (snaps + 0.5) * args.seconds / 2:
                    cv2.imwrite(str(snap_dir / f"test_{n}_{snaps + 1}.jpg"), view)
                    snaps += 1
                if read_key(tracker) in QUIT_KEYS or window_closed():
                    print("Test cancelled.")
                    return
            results.append((instruction, want, frames, faced, scored, raw_ok,
                            state_ok, state_n))
    finally:
        cam.release()
        cv2.destroyAllWindows()

    if rec["ctx"]:
        TESTS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(TESTS_DIR / f"test_{datetime.now():%Y%m%d_%H%M%S}.npz",
                            anchor=ANCHOR,
                            **{k: np.array(v, {"frame": np.int32, "turn": np.float32}
                                              .get(k, np.uint8)) for k, v in rec.items()})

    print()
    print(f"{'step':42s} {'face found':>10s}   "
          f"{'right ear (frame / state)':>26s}   {'left ear (frame / state)':>25s}")
    tot = {s: [0, 0, 0, 0] for s in (0, 1)}
    for instruction, want, frames, faced, scored, raw_ok, state_ok, state_n in results:
        cells = []
        for name in ("right", "left"):
            side = names.index(name)
            tag = "IN " if want[name] else "out"
            if scored[side]:
                fr = raw_ok[side] / scored[side] * 100
                st = state_ok[side] / max(state_n[side], 1) * 100
                cells.append(f"{tag}  {fr:5.1f}% / {st:5.1f}%")
                for i, v in enumerate((raw_ok[side], scored[side],
                                       state_ok[side], state_n[side])):
                    tot[side][i] += v
            else:
                cells.append(f"{tag}  {'no data':>15s}")
        face = faced / frames * 100 if frames else 0
        print(f"{instruction:42s} {face:9.0f}%   {cells[0]:>26s}   {cells[1]:>25s}")
    for name in ("right", "left"):
        side = names.index(name)
        r, n_, s_, sn = tot[side]
        if n_:
            print(f"Overall {name:5s} ear: {r / n_ * 100:5.1f}% of single frames correct, "
                  f"{s_ / max(sn, 1) * 100:5.1f}% smoothed state correct")
    if snap_dir:
        print(f"Snapshots saved in {snap_dir}")
    print("Run 'train' so the model also learns from this test.")


def cmd_preview(args):
    """Show where the ear patches land - no model needed. Handy to check the
    head model while you turn your head."""
    cam = open_camera(args.camera)
    tracker = FaceTracker()
    snap_dir = Path(args.snapshots) if args.snapshots else None
    if snap_dir:
        snap_dir.mkdir(parents=True, exist_ok=True)
    cv2.namedWindow(WINDOW)
    t0 = time.monotonic()
    snaps = 0
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                continue
            el = time.monotonic() - t0 - (args.ready if args.seconds else 0)
            if args.seconds and el > args.seconds:
                break
            face = tracker.update(frame)
            crops = ear_patches(frame, face) if face is not None else [None, None]
            draw_ignored(frame, tracker)
            draw_face(frame, face, ((0, 255, 255), (0, 255, 255)))
            view = cv2.flip(frame, 1)
            if args.seconds and el < 0:
                put_text(view, f"Get ready (earbuds in) - starting in {-el:3.1f}s",
                         (10, 25), (0, 255, 255), 0.7)
            elif args.seconds:
                move = TEST_MOVES[int(el / 2.5) % len(TEST_MOVES)]
                put_text(view, f"Now: {move}   ({args.seconds - el:3.0f}s)", (10, 25),
                         (0, 255, 255), 0.7)
            put_text(view, "Check: each yellow box should sit on an ear", (10, 50))
            show_crops(view, crops, [(0, 255, 255)] * 2)
            help_line(view, 72)
            cv2.imshow(WINDOW, view)
            if snap_dir and el > (snaps + 0.5) * 2.5 and snaps < 8 and el >= 0:
                cv2.imwrite(str(snap_dir / f"preview_{snaps + 1}.jpg"), view)
                snaps += 1
            if read_key(tracker) in QUIT_KEYS or window_closed():
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Detect in-ear headphones via webcam.")
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    sub = ap.add_subparsers(dest="command", required=True)

    c = sub.add_parser("calibrate", help="record examples with/without earbuds and train")
    c.add_argument("--rounds", type=int, default=3,
                   help="how many times to alternate IN/OUT (default 3)")
    c.add_argument("--samples", type=int, default=70,
                   help="frames to record per step (default 70)")
    c.add_argument("--reset", action="store_true",
                   help="discard earlier calibration data instead of adding to it")
    c.set_defaults(func=cmd_calibrate)

    t = sub.add_parser("train", help="retrain from calibration + saved test sessions")
    t.set_defaults(func=cmd_train)

    te = sub.add_parser("test", help="guided live accuracy check, per ear")
    te.add_argument("--seconds", type=float, default=10, help="scored seconds per step")
    te.add_argument("--prep", type=float, default=6, help="seconds to swap earbuds")
    te.add_argument("--swap-sides", action="store_true")
    te.add_argument("--snapshots", metavar="DIR", help="save annotated frames per step")
    te.set_defaults(func=cmd_test)

    pv = sub.add_parser("preview", help="show where the ear patches land (no model needed)")
    pv.add_argument("--seconds", type=float, default=0,
                    help="stop after this many seconds and prompt head moves (0 = until Q)")
    pv.add_argument("--ready", type=float, default=5,
                    help="countdown before the timed part starts (default 5 s)")
    pv.add_argument("--snapshots", metavar="DIR", help="save annotated frames")
    pv.set_defaults(func=cmd_preview)

    r = sub.add_parser("run", help="live detection")
    r.add_argument("--no-preview", dest="preview", action="store_false",
                   help="no window, just print state changes (lightest)")
    r.add_argument("--fps", type=float, default=8,
                   help="detections per second (default 8; lower = less CPU)")
    r.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                   help="probability needed to count an ear as 'in' "
                        f"(default {DEFAULT_THRESHOLD})")
    r.add_argument("--smoothing", type=float, default=0.7,
                   help="0..1, higher = steadier but slower to react (default 0.7)")
    r.add_argument("--hold", type=float, default=2.0,
                   help="seconds without a face before reporting 'no face'")
    r.add_argument("--swap-sides", action="store_true",
                   help="swap left/right if your camera mirrors the image")
    r.add_argument("--on-change", metavar="CMD",
                   help="shell command to run on every state change; "
                        "{state} is replaced by both/left/right/none/no face")
    r.set_defaults(func=cmd_run)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
