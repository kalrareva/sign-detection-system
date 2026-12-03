"""Hand detection + cropping, shared by the web app and the data collector.

Uses MediaPipe's Tasks API (works with current MediaPipe releases). The small
hand-landmark model file is downloaded automatically on first run.

Using the same crop at training time and at inference time is what makes the
model work on a live webcam.
"""
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

DEFAULT_MARGIN = 0.20  # extra space around the hand, as a fraction of hand size
DEFAULT_BG_COLOR = (245, 245, 245)  # plain light background matching training data
HAND_MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"

_FINGER_CHAINS = (
    (0, 1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
    (5, 9, 13, 17),
)
_PALM_IDX = [0, 1, 2, 5, 9, 13, 17]
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)


def ensure_hand_model(path=HAND_MODEL_PATH):
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading the MediaPipe hand-landmark model (~8 MB)...")
    try:
        urllib.request.urlretrieve(HAND_MODEL_URL, path)
    except Exception as e:
        path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download the hand model ({e}). Download it manually from\n"
            f"  {HAND_MODEL_URL}\nand save it as {path}"
        )
    return path


def isolate_hand(crop_bgr, crop_landmarks, bg_color=DEFAULT_BG_COLOR, work_size=160, pad_frac=0.20):
    """Segment the hand from its background using MediaPipe landmarks + GrabCut,
    then center it on a square plain background matching the model's training scale.
    """
    h, w = crop_bgr.shape[:2]
    if h < 16 or w < 16:
        return crop_bgr

    work = cv2.resize(crop_bgr, (work_size, work_size), interpolation=cv2.INTER_AREA)
    pts = np.array(
        [
            [
                int(np.clip(lx, 0.0, 1.0) * (work_size - 1)),
                int(np.clip(ly, 0.0, 1.0) * (work_size - 1)),
            ]
            for lx, ly in crop_landmarks
        ],
        dtype=np.int32,
    )
    hand_span = max(
        int(pts[:, 0].max() - pts[:, 0].min()),
        int(pts[:, 1].max() - pts[:, 1].min()),
        20,
    )

    core_fg = np.zeros((work_size, work_size), dtype=np.uint8)
    prob_fg = np.zeros((work_size, work_size), dtype=np.uint8)
    allowed = np.zeros((work_size, work_size), dtype=np.uint8)

    palm = pts[_PALM_IDX]
    cv2.fillConvexPoly(core_fg, palm, 255)
    cv2.fillConvexPoly(prob_fg, palm, 255)
    cv2.fillConvexPoly(allowed, palm, 255)

    k_palm_pr = max(3, int(hand_span * 0.05) | 1)
    k_palm_al = max(5, int(hand_span * 0.12) | 1)
    prob_fg = cv2.dilate(
        prob_fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_palm_pr, k_palm_pr))
    )
    allowed = cv2.dilate(
        allowed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_palm_al, k_palm_al))
    )

    # Keep finger thicknesses tight so gaps between spread fingers stay background
    t_core = max(2, int(hand_span * 0.03))
    t_prob = max(4, int(hand_span * 0.075))
    t_allow = max(7, int(hand_span * 0.15))

    for chain in _FINGER_CHAINS:
        for a, b in zip(chain, chain[1:]):
            p1, p2 = tuple(pts[a]), tuple(pts[b])
            cv2.line(core_fg, p1, p2, 255, thickness=t_core)
            cv2.line(prob_fg, p1, p2, 255, thickness=t_prob)
            cv2.line(allowed, p1, p2, 255, thickness=t_allow)

    gc_mask = np.full((work_size, work_size), cv2.GC_BGD, dtype=np.uint8)
    gc_mask[allowed > 0] = cv2.GC_PR_BGD
    gc_mask[prob_fg > 0] = cv2.GC_PR_FGD
    gc_mask[core_fg > 0] = cv2.GC_FGD

    has_fg = np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD))
    has_bg = np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD))

    if has_fg and has_bg:
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(work, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
            fg = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)) & (allowed > 0)
            fg = fg | (core_fg > 0)
        except cv2.error:
            fg = prob_fg > 0
    else:
        fg = prob_fg > 0

    fg_u8 = fg.astype(np.uint8) * 255
    fg_u8 = cv2.morphologyEx(
        fg_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )

    alpha = cv2.resize(fg_u8, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    alpha = cv2.GaussianBlur(alpha, (5, 5), 0)[..., None]

    bg = np.full_like(crop_bgr, bg_color, dtype=np.float32)
    isolated = (crop_bgr.astype(np.float32) * alpha + bg * (1.0 - alpha)).clip(0, 255).astype(np.uint8)

    if pad_frac <= 0:
        return isolated

    side = int(max(h, w) * (1.0 + 2.0 * pad_frac))
    canvas = np.full((side, side, 3), bg_color, dtype=np.uint8)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = isolated
    return canvas


class HandCropper:
    def __init__(self, margin=DEFAULT_MARGIN, min_confidence=0.5, isolate_bg=True):
        self.margin = margin
        self.isolate_bg = isolate_bg
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(ensure_hand_model())),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=min_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, bgr):
        """Return a dict with the cropped hand, or None if no hand is found."""
        h, w = bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        result = self._landmarker.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        )
        if not result.hand_landmarks:
            return None

        pts = result.hand_landmarks[0]
        world_pts = (
            result.hand_world_landmarks[0]
            if result.hand_world_landmarks
            else pts
        )
        xs = np.array([p.x for p in pts]) * w
        ys = np.array([p.y for p in pts]) * h

        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        side = max(xs.max() - xs.min(), ys.max() - ys.min()) * (1 + 2 * self.margin)

        x1, x2 = int(max(0, cx - side / 2)), int(min(w, cx + side / 2))
        y1, y2 = int(max(0, cy - side / 2)), int(min(h, cy + side / 2))
        raw_crop = bgr[y1:y2, x1:x2]
        if raw_crop.size == 0:
            return None

        cw = max(1, x2 - x1)
        ch = max(1, y2 - y1)
        crop_lms = [((p.x * w - x1) / cw, (p.y * h - y1) / ch) for p in pts]
        crop = isolate_hand(raw_crop, crop_lms) if self.isolate_bg else raw_crop

        return {
            "crop": crop,
            "raw_crop": raw_crop,
            "box": (x1, y1, x2, y2),
            "box_norm": (x1 / w, y1 / h, x2 / w, y2 / h),
            "landmarks": [(float(p.x), float(p.y)) for p in pts],
            "world_landmarks": [(float(p.x), float(p.y), float(p.z)) for p in world_pts],
        }

    def close(self):
        self._landmarker.close()
