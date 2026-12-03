"""Hand detection, square cropping, and overlay drawing utilities.

Uses MediaPipe's Tasks API (HandLandmarker) in either IMAGE mode (for single
images) or VIDEO mode (for fast continuous webcam tracking). The ~8 MB task
model is downloaded automatically on first run if missing.
"""
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

DEFAULT_MARGIN = 0.22  # extra space around the hand, as a fraction of hand size
DEFAULT_BG_COLOR = (245, 245, 245)
HAND_MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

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


def _square_crop_with_padding(bgr, cx, cy, side):
    """Extract a square crop centered at (cx, cy), replicating border pixels at edges
    so hands near the frame boundary are never squished into narrow rectangles.
    """
    h, w = bgr.shape[:2]
    side = max(16, int(round(side)))
    half = side / 2.0

    x1 = int(round(cx - half))
    y1 = int(round(cy - half))
    x2 = x1 + side
    y2 = y1 + side

    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - w)
    pad_bottom = max(0, y2 - h)

    vx1 = max(0, x1)
    vy1 = max(0, y1)
    vx2 = min(w, x2)
    vy2 = min(h, y2)

    patch = bgr[vy1:vy2, vx1:vx2]
    if patch.size == 0:
        return None, (0, 0, 0, 0), (0, 0, 0, 0)

    if pad_left or pad_top or pad_right or pad_bottom:
        patch = cv2.copyMakeBorder(
            patch,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_REPLICATE,
        )

    box = (max(0, x1), max(0, y1), min(w, x2), min(h, y2))
    return patch, (x1, y1, x2, y2), box


def isolate_hand(crop_bgr, crop_landmarks, bg_color=DEFAULT_BG_COLOR, work_size=160, pad_frac=0.0):
    """Segment the hand from its background using MediaPipe landmarks + GrabCut."""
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
    k_palm_al = max(5, int(hand_span * 0.14) | 1)
    prob_fg = cv2.dilate(
        prob_fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_palm_pr, k_palm_pr))
    )
    allowed = cv2.dilate(
        allowed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_palm_al, k_palm_al))
    )

    t_core = max(2, int(hand_span * 0.035))
    t_prob = max(4, int(hand_span * 0.085))
    t_allow = max(7, int(hand_span * 0.16))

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


def draw_hand_annotations(
    bgr,
    detection,
    show_skeleton=True,
    box_color=(34, 211, 182),
    trail_points=None,
):
    """Draw bounding box, 21 hand landmarks, and optional motion trail onto bgr."""
    h, w = bgr.shape[:2]
    if detection is not None:
        x1, y1, x2, y2 = detection["box"]
        cv2.rectangle(bgr, (x1, y1), (x2, y2), box_color, 2)

        if show_skeleton:
            pts = [(int(px * w), int(py * h)) for px, py in detection["landmarks"]]
            for a, b in HAND_CONNECTIONS:
                cv2.line(bgr, pts[a], pts[b], (255, 110, 124), 2, cv2.LINE_AA)
            for px, py in pts:
                cv2.circle(bgr, (px, py), 4, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(bgr, (px, py), 4, (92, 64, 220), 1, cv2.LINE_AA)

    if trail_points and len(trail_points) >= 2:
        pts_t = [(int(px * w), int(py * h)) for px, py in trail_points]
        for i in range(1, len(pts_t)):
            cv2.line(bgr, pts_t[i - 1], pts_t[i], (0, 215, 255), 3, cv2.LINE_AA)
    return bgr


class HandCropper:
    """Detect one hand and return a square crop + normalized 2D & 3D landmarks."""

    def __init__(
        self,
        margin=DEFAULT_MARGIN,
        min_confidence=0.35,
        isolate_bg=False,
        video_mode=False,
    ):
        self.margin = margin
        self.isolate_bg = isolate_bg
        self.video_mode = video_mode
        self._last_ts = -1

        running_mode = vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(ensure_hand_model())),
            running_mode=running_mode,
            num_hands=1,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, bgr, timestamp_ms=None):
        """Return a dict with the cropped hand and landmarks, or None if no hand is found."""
        if bgr is None or bgr.size == 0:
            return None
        h, w = bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self.video_mode:
            if timestamp_ms is None:
                ts = self._last_ts + 33
            else:
                ts = int(timestamp_ms)
                if ts <= self._last_ts:
                    ts = self._last_ts + 1
            self._last_ts = ts
            result = self._landmarker.detect_for_video(mp_img, ts)
        else:
            result = self._landmarker.detect(mp_img)

        if not result.hand_landmarks:
            return None

        pts = result.hand_landmarks[0]
        world_pts = (
            result.hand_world_landmarks[0]
            if result.hand_world_landmarks
            else pts
        )
        xs = np.array([p.x for p in pts], dtype=np.float32) * w
        ys = np.array([p.y for p in pts], dtype=np.float32) * h

        cx = float((xs.min() + xs.max()) * 0.5)
        cy = float((ys.min() + ys.max()) * 0.5)
        span = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()), 20.0)
        side = span * (1.0 + 2.0 * self.margin)

        raw_crop, sq_bounds, box = _square_crop_with_padding(bgr, cx, cy, side)
        if raw_crop is None or raw_crop.size == 0:
            return None

        sx1, sy1, sx2, sy2 = sq_bounds
        cw = max(1.0, float(sx2 - sx1))
        ch = max(1.0, float(sy2 - sy1))
        crop_lms = [((p.x * w - sx1) / cw, (p.y * h - sy1) / ch) for p in pts]
        crop = isolate_hand(raw_crop, crop_lms, pad_frac=0.0) if self.isolate_bg else raw_crop

        return {
            "crop": crop,
            "raw_crop": raw_crop,
            "box": box,
            "box_norm": (box[0] / w, box[1] / h, box[2] / w, box[3] / h),
            "landmarks": [(float(p.x), float(p.y)) for p in pts],
            "world_landmarks": [(float(p.x), float(p.y), float(p.z)) for p in world_pts],
            "frame_aspect": float(w) / max(1.0, float(h)),
        }

    def close(self):
        self._landmarker.close()
