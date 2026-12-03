"""Background-invariant ASL alphabet classifier using MediaPipe 3D hand landmarks
plus continuous motion-trajectory detection for dynamic letters ('J' and 'Z').

Operates purely on the 21 3D hand joint coordinates from MediaPipe (with
aspect-corrected 2D directional cues), so it is invariant to background,
lighting, skin tone, and left/right hand mirroring.
"""
import math
from collections import deque

import numpy as np


def _dist(a, b):
    return float(np.linalg.norm(a - b))


def _angle_deg(a, b, c):
    """Angle at vertex b (in degrees, 0..180) formed by segments b->a and b->c."""
    ba = a - b
    bc = c - b
    na = np.linalg.norm(ba)
    nc = np.linalg.norm(bc)
    if na < 1e-6 or nc < 1e-6:
        return 180.0
    cos_t = float(np.clip(np.dot(ba, bc) / (na * nc), -1.0, 1.0))
    return math.degrees(math.acos(cos_t))


def _at_most(val, limit, softness=0.10):
    """Smooth step: ~1.0 when val <= limit, decaying toward 0 above limit."""
    z = (val - limit) / max(softness, 1e-5)
    z = max(-20.0, min(20.0, z))
    return 1.0 / (1.0 + math.exp(z))


def _at_least(val, limit, softness=0.10):
    """Smooth step: ~1.0 when val >= limit, decaying toward 0 below limit."""
    return _at_most(-val, -limit, softness=softness)


def _near(d, target=0.0, scale=0.30):
    return math.exp(-((d - target) / max(scale, 1e-5)) ** 2)


def _finger_ext(pts, mcp, pip, dip, tip, palm_len):
    """Return continuous extension score in [0, 1] (0=curled, 1=straight)."""
    a_pip = _angle_deg(pts[mcp], pts[pip], pts[dip])
    a_dip = _angle_deg(pts[pip], pts[dip], pts[tip])
    d_tip = _dist(pts[tip], pts[0]) / palm_len
    d_pip = _dist(pts[pip], pts[0]) / palm_len
    d_tip_mcp = _dist(pts[tip], pts[mcp]) / palm_len

    ang_score = np.clip((min(a_pip, a_dip) - 98.0) / 62.0, 0.0, 1.0)
    reach_score = np.clip((d_tip - d_pip * 0.96) / (0.42 * d_pip + 1e-4), 0.0, 1.0)
    span_score = np.clip((d_tip_mcp - 0.50) / 0.40, 0.0, 1.0)
    return float(0.55 * ang_score + 0.25 * reach_score + 0.20 * span_score)


def _finger_hook(pts, mcp, pip, dip, tip, palm_len):
    """Return score in [0, 1] for a hooked/curved finger (like 'X', 'C', 'O')."""
    a_mcp = _angle_deg(pts[0], pts[mcp], pts[pip])
    a_pip = _angle_deg(pts[mcp], pts[pip], pts[dip])
    d_tip_0 = _dist(pts[tip], pts[0]) / palm_len
    d_tip_mcp = _dist(pts[tip], pts[mcp]) / palm_len

    s_mcp = np.clip((a_mcp - 95.0) / 45.0, 0.0, 1.0)
    s_pip = np.clip(1.0 - abs(a_pip - 98.0) / 48.0, 0.0, 1.0)
    s_dist = np.clip((d_tip_0 - 0.80) / 0.40, 0.0, 1.0)
    s_open = np.clip((d_tip_mcp - 0.38) / 0.35, 0.0, 1.0)
    return float(s_mcp * s_pip * s_dist * s_open)


def _finger_dir_2d(lm2_iso, a_idx, b_idx):
    vec = lm2_iso[b_idx] - lm2_iso[a_idx]
    length = max(float(np.linalg.norm(vec)), 1e-4)
    return float(vec[0] / length), float(vec[1] / length)


def classify_landmarks(landmarks_2d, world_landmarks_3d, frame_aspect=1.0):
    """Return sorted list of (label, confidence) for the 21 MediaPipe landmarks."""
    pts = np.array(world_landmarks_3d, dtype=np.float32)
    lm2_raw = np.array(landmarks_2d, dtype=np.float32)
    lm2 = lm2_raw.copy()
    lm2[:, 0] *= float(frame_aspect)

    palm_len = max(_dist(pts[0], pts[9]), 1e-4)
    palm_2d = max(float(np.linalg.norm(lm2[9] - lm2[0])), 1e-4)

    # Finger extension & hook scores [0..1]
    ext_i = _finger_ext(pts, 5, 6, 7, 8, palm_len)
    ext_m = _finger_ext(pts, 9, 10, 11, 12, palm_len)
    ext_r = _finger_ext(pts, 13, 14, 15, 16, palm_len)
    ext_p = _finger_ext(pts, 17, 18, 19, 20, palm_len)

    hook_i = _finger_hook(pts, 5, 6, 7, 8, palm_len)
    hook_m = _finger_hook(pts, 9, 10, 11, 12, palm_len)
    hook_r = _finger_hook(pts, 13, 14, 15, 16, palm_len)

    # Thumb geometry
    a_thumb = _angle_deg(pts[2], pts[3], pts[4])
    thumb_straight = float(np.clip((a_thumb - 122.0) / 42.0, 0.0, 1.0))

    d_t_imcp = _dist(pts[4], pts[5]) / palm_len
    d_t_mmcp = _dist(pts[4], pts[9]) / palm_len
    d_t_rmcp = _dist(pts[4], pts[13]) / palm_len
    d_t_pmcp = _dist(pts[4], pts[17]) / palm_len

    # Lateral coordinate of thumb tip along knuckle axis (index MCP=0.0 -> pinky MCP=1.0)
    knuckle_vec = pts[17] - pts[5]
    knuckle_sq = max(float(np.dot(knuckle_vec, knuckle_vec)), 1e-6)
    t_lat = float(np.dot(pts[4] - pts[5], knuckle_vec) / knuckle_sq)

    # Thumb abducted OUT away from palm (radial side, not tucked across palm toward pinky)
    thumb_out = float(np.clip((d_t_imcp - 0.48) / 0.35, 0.0, 1.0)) * _at_most(t_lat, 0.12, softness=0.14)
    thumb_across = float(np.clip(1.0 - (d_t_pmcp - 0.35) / 0.55, 0.0, 1.0)) * _at_least(t_lat, 0.15, softness=0.15)

    # Key normalized 3D distances
    d_t_itip = _dist(pts[4], pts[8]) / palm_len
    d_t_mtip = _dist(pts[4], pts[12]) / palm_len
    d_t_mdip = _dist(pts[4], pts[11]) / palm_len
    d_t_rtip = _dist(pts[4], pts[16]) / palm_len
    d_t_ptip = _dist(pts[4], pts[20]) / palm_len
    d_t_pdip = _dist(pts[4], pts[19]) / palm_len

    d_t_ipip = _dist(pts[4], pts[6]) / palm_len
    d_t_mpip = _dist(pts[4], pts[10]) / palm_len
    d_t_rpip = _dist(pts[4], pts[14]) / palm_len
    d_t_ppip = _dist(pts[4], pts[18]) / palm_len

    d_i_m = _dist(pts[8], pts[12]) / palm_len
    d_m_r = _dist(pts[12], pts[16]) / palm_len
    d_r_p = _dist(pts[16], pts[20]) / palm_len
    spread_avg = (d_i_m + d_m_r + d_r_p) / 3.0

    d_itip_imcp = _dist(pts[8], pts[5]) / palm_len
    d_mtip_mmcp = _dist(pts[12], pts[9]) / palm_len
    d_itip_0 = _dist(pts[8], pts[0]) / palm_len
    d_mtip_0 = _dist(pts[12], pts[0]) / palm_len
    d_t_0 = _dist(pts[4], pts[0]) / palm_len

    # In 3D camera-aligned world coords, smaller z is closer to the camera.
    # For S, thumb crosses in front of curled fingers; for T/N/M, thumb tucks under fingers.
    min_finger_z = min(float(pts[7][2]), float(pts[11][2]), float(pts[15][2]))
    thumb_in_front = _at_most(float(pts[4][2]) - min_finger_z, 0.008, softness=0.012)

    # 2D pointing directions (aspect-corrected)
    dx_i, dy_i = _finger_dir_2d(lm2, 5, 8)
    dx_m, dy_m = _finger_dir_2d(lm2, 9, 12)
    dx_t, dy_t = _finger_dir_2d(lm2, 2, 4)

    pointing_side_i = float(np.clip((abs(dx_i) - abs(dy_i) + 0.12) / 0.45, 0.0, 1.0))
    pointing_side_m = float(np.clip((abs(dx_m) - abs(dy_m) + 0.12) / 0.45, 0.0, 1.0))
    pointing_down_i = float(np.clip((dy_i - 0.22) / 0.45, 0.0, 1.0))
    pointing_down_m = float(np.clip((dy_m - 0.20) / 0.45, 0.0, 1.0))
    pointing_up_i = float(np.clip((-dy_i - 0.15) / 0.45, 0.0, 1.0))
    pointing_up_m = float(np.clip((-dy_m - 0.15) / 0.45, 0.0, 1.0))
    pointing_up_im = 0.5 * (pointing_up_i + pointing_up_m)

    # Crossed-fingers detector (R vs U/V): compare lateral tip order vs MCP order
    u_palm = lm2[5] - lm2[9]
    u_palm_norm = max(float(np.linalg.norm(u_palm)), 1e-4)
    lat_tip_ratio = float(np.dot(lm2[8] - lm2[12], u_palm) / (u_palm_norm * palm_2d))
    crossed_score = float(np.clip((0.08 - lat_tip_ratio) / 0.18, 0.0, 1.0)) * _at_most(d_i_m, 0.34, 0.08)
    uncrossed_score = float(np.clip((lat_tip_ratio - 0.02) / 0.16, 0.0, 1.0))

    def up(x):
        return x

    def dn(x):
        return 1.0 - x

    scores = {}

    # ---------------- 4 fingers up: B, space ----------------
    four_up = up(ext_i) * up(ext_m) * up(ext_r) * up(ext_p)
    b_together = _at_most(d_i_m, 0.34, 0.08) * _at_most(d_m_r, 0.34, 0.08)
    scores["B"] = four_up * b_together * (0.4 + 0.6 * dn(thumb_out)) * _at_most(d_t_pmcp, 0.92, 0.20)
    scores["space"] = four_up * _at_least(spread_avg, 0.33, 0.08) * (0.35 + 0.65 * thumb_out)

    # ---------------- 3 fingers up: W, F ----------------
    scores["W"] = (
        up(ext_i) * up(ext_m) * up(ext_r) * dn(ext_p)
        * _at_most(min(d_t_ptip, d_t_pdip), 0.48, 0.14)
    )
    scores["F"] = (
        (1.0 - max(0.0, ext_i - 0.55) * 2.0) * dn(ext_i * 0.7)
        * up(ext_m) * up(ext_r) * up(ext_p)
        * _at_most(d_t_itip, 0.34, 0.10)
    )

    # ---------------- 2 fingers up: U, V, R, K, H, P ----------------
    two_im = up(ext_i) * up(ext_m) * dn(ext_r) * dn(ext_p)

    # K: thumb is straight and tucked right against middle proximal/PIP joint
    k_thumb_cue = (
        _at_most(d_t_mpip, 0.34, 0.09)
        * _at_least(d_t_0, 0.85, 0.15)
        * (1.0 if d_t_mpip < d_t_rmcp + 0.05 else 0.3)
        * (0.4 + 0.6 * thumb_straight)
    )
    scores["R"] = two_im * pointing_up_im * crossed_score
    scores["U"] = two_im * pointing_up_im * uncrossed_score * _at_most(d_i_m, 0.32, 0.07) * dn(thumb_out)
    scores["K"] = two_im * pointing_up_im * uncrossed_score * _at_least(d_i_m, 0.20, 0.07) * k_thumb_cue
    scores["V"] = two_im * pointing_up_im * uncrossed_score * _at_least(d_i_m, 0.32, 0.08) * (1.0 - 0.75 * k_thumb_cue)
    scores["H"] = two_im * min(pointing_side_i, pointing_side_m) * _at_most(d_i_m, 0.38, 0.10)
    scores["P"] = (
        up(ext_i) * (0.4 + 0.6 * up(ext_m)) * dn(ext_r) * dn(ext_p)
        * max(pointing_down_m, pointing_down_i)
        * _at_most(d_t_mpip, 0.65, 0.18)
    )

    # ---------------- 1 finger up: D, L, G, Q, X, I, Y ----------------
    only_i = up(ext_i) * dn(ext_m) * dn(ext_r) * dn(ext_p)
    thumb_side_l = float(np.clip((abs(dx_t) - 0.30) / 0.40, 0.0, 1.0))
    scores["D"] = (
        only_i * pointing_up_i
        * (0.35 + 0.65 * _at_most(min(d_t_mtip, d_t_mdip), 0.40, 0.12))
        * _at_most(d_t_imcp, 0.72, 0.16)
    )
    scores["L"] = (
        only_i * pointing_up_i
        * thumb_out * thumb_straight
        * _at_least(d_t_mtip, 0.55, 0.15)
        * (0.5 + 0.5 * thumb_side_l)
    )
    scores["G"] = (
        only_i * pointing_side_i
        * (0.45 + 0.55 * thumb_straight)
        * (1.0 - pointing_down_i)
    )
    scores["Q"] = (
        only_i * pointing_down_i
        * (0.55 + 0.45 * max(thumb_out, float(dy_t > 0.2)))
    )
    # X: index hooked, middle/ring/pinky tightly curled (not C-curved)
    others_tight = dn(ext_m) * dn(ext_r) * dn(ext_p) * dn(hook_m * 0.7) * dn(hook_r * 0.7)
    scores["X"] = hook_i * (1.0 - max(0.0, ext_i - 0.45) * 1.5) * others_tight * _at_most(d_t_imcp, 0.78, 0.18)

    only_p = dn(ext_i) * dn(ext_m) * dn(ext_r) * up(ext_p)
    scores["I"] = only_p * _at_most(d_t_imcp, 0.60, 0.14)
    scores["Y"] = only_p * thumb_out * thumb_straight

    # ---------------- Curved hand: C, O ----------------
    curved_im = (0.70 + 0.30 * max(hook_i, hook_m)) * dn(ext_i * 0.75) * dn(ext_m * 0.75) * dn(ext_r * 0.8) * dn(ext_p * 0.8)
    not_tucked = _at_least(d_itip_imcp, 0.42, 0.08) * _at_least(d_mtip_mmcp, 0.42, 0.08)
    scores["O"] = (
        curved_im * not_tucked
        * _at_most(d_t_itip, 0.34, 0.09)
        * _at_most(d_t_mtip, 0.48, 0.12)
    )
    scores["C"] = (
        curved_im * not_tucked
        * _at_least(d_t_itip, 0.40, 0.08)
        * _at_most(d_t_itip, 1.35, 0.25)
    )

    # ---------------- Fist family: A, S, E, T, N, M ----------------
    fist = dn(ext_i) * dn(ext_m) * dn(ext_r) * dn(ext_p) * dn(0.4 * max(hook_i, hook_m))
    a_side = _at_most(t_lat, 0.15, 0.15) * _at_least(d_t_pmcp, 0.75, 0.16)
    scores["A"] = fist * thumb_straight * a_side * _at_most(d_t_imcp, 0.70, 0.18)

    # E: all 4 fingertips rest above the bent thumb (tips near thumb, not tucked down at wrist)
    e_tips = _at_most(d_t_itip, 0.44, 0.12) * _at_most(d_t_mtip, 0.46, 0.12) * _at_most(d_t_rtip, 0.56, 0.14)
    e_not_s = _at_least(0.5 * (d_itip_0 + d_mtip_0), 0.72, 0.14)
    scores["E"] = dn(ext_i) * dn(ext_m) * dn(ext_r) * dn(ext_p) * e_tips * e_not_s * dn(thumb_out)

    # S: thumb crosses in front of tightly curled fingers (index..ring range)
    s_across = _at_least(t_lat, 0.16, 0.12) * _at_most(t_lat, 0.74, 0.14) * _at_most(d_t_mpip, 0.54, 0.14)
    scores["S"] = fist * s_across * (0.20 + 0.80 * thumb_in_front) * (0.55 + 0.45 * thumb_across)

    # T, N, M: thumb tucked under fingers between consecutive knuckles along knuckle axis
    tucked = fist * dn(thumb_out) * (0.25 + 0.75 * (1.0 - thumb_in_front))
    scores["T"] = tucked * _near(t_lat, 0.22, 0.18) * _at_most(min(d_t_ipip, d_t_imcp), 0.48, 0.14)
    scores["N"] = tucked * _near(t_lat, 0.52, 0.18) * _at_most(min(d_t_mpip, d_t_mmcp), 0.48, 0.14)
    scores["M"] = tucked * _near(t_lat, 0.86, 0.22) * _at_most(min(d_t_rpip, d_t_ppip), 0.52, 0.14)

    # Clean up bounds [0, 1]
    labels = list(scores.keys())
    raw = np.array([max(0.0, min(1.0, float(scores[k]))) for k in labels], dtype=np.float32)

    # Add "nothing" fallback when no sign fits well (e.g., transitional movements)
    max_raw = float(raw.max())
    nothing_score = max(0.0, 0.22 - max_raw) * 1.5
    labels.append("nothing")
    raw = np.append(raw, np.float32(nothing_score))

    logits = raw * 7.5
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()

    order = np.argsort(-probs)
    return [(labels[i], round(float(probs[i]), 4)) for i in order]


class MotionSignDetector:
    """Detects dynamic ASL letters 'J' and 'Z' from continuous landmark streams.

    - 'J': Pinky extended (I-pose) tracing a downward + sideways + upward hook.
    - 'Z': Index extended (D/1-pose) tracing a 3-segment horizontal -> diagonal -> horizontal zigzag.
    """

    def __init__(self, window_seconds=1.6, cooldown_seconds=1.0):
        self.window_seconds = window_seconds
        self.cooldown_seconds = cooldown_seconds
        self._j_pts = deque()
        self._z_pts = deque()
        self._last_trigger_ts = -10.0

    def reset(self):
        self._j_pts.clear()
        self._z_pts.clear()

    def update(self, timestamp_s, landmarks_2d, world_landmarks_3d, frame_aspect=1.0):
        """Feed one frame's landmarks.

        Returns (detected_label_or_None, confidence, trail_points_2d).
        """
        if landmarks_2d is None or world_landmarks_3d is None:
            self.reset()
            return None, 0.0, []

        # Prune old samples
        cutoff = timestamp_s - self.window_seconds
        while self._j_pts and self._j_pts[0][0] < cutoff:
            self._j_pts.popleft()
        while self._z_pts and self._z_pts[0][0] < cutoff:
            self._z_pts.popleft()

        if timestamp_s - self._last_trigger_ts < self.cooldown_seconds:
            return None, 0.0, []

        pts = np.array(world_landmarks_3d, dtype=np.float32)
        palm_len = max(_dist(pts[0], pts[9]), 1e-4)

        ext_i = _finger_ext(pts, 5, 6, 7, 8, palm_len)
        ext_m = _finger_ext(pts, 9, 10, 11, 12, palm_len)
        ext_r = _finger_ext(pts, 13, 14, 15, 16, palm_len)
        ext_p = _finger_ext(pts, 17, 18, 19, 20, palm_len)

        lm2_raw = np.array(landmarks_2d, dtype=np.float32)
        lm2 = lm2_raw.copy()
        lm2[:, 0] *= float(frame_aspect)
        palm_2d = max(float(np.linalg.norm(lm2[9] - lm2[0])), 0.04)

        is_i_pose = ext_p > 0.55 and ext_i < 0.45 and ext_m < 0.45 and ext_r < 0.45
        is_d_pose = ext_i > 0.55 and ext_m < 0.45 and ext_r < 0.45 and ext_p < 0.45

        if is_i_pose:
            self._j_pts.append((timestamp_s, lm2[20].copy(), lm2_raw[20].copy(), palm_2d))
        elif self._j_pts and (timestamp_s - self._j_pts[-1][0] > 0.25):
            self._j_pts.clear()

        if is_d_pose:
            self._z_pts.append((timestamp_s, lm2[8].copy(), lm2_raw[8].copy(), palm_2d))
        elif self._z_pts and (timestamp_s - self._z_pts[-1][0] > 0.25):
            self._z_pts.clear()

        # Check J trajectory
        j_conf = self._check_j()
        if j_conf >= 0.80:
            trail = [(float(p[2][0]), float(p[2][1])) for p in self._j_pts]
            self.reset()
            self._last_trigger_ts = timestamp_s
            return "J", round(j_conf, 3), trail

        # Check Z trajectory
        z_conf = self._check_z()
        if z_conf >= 0.80:
            trail = [(float(p[2][0]), float(p[2][1])) for p in self._z_pts]
            self.reset()
            self._last_trigger_ts = timestamp_s
            return "Z", round(z_conf, 3), trail

        # Return active trail for visual feedback
        if len(self._j_pts) >= 3 and is_i_pose:
            return None, 0.0, [(float(p[2][0]), float(p[2][1])) for p in self._j_pts]
        if len(self._z_pts) >= 3 and is_d_pose:
            return None, 0.0, [(float(p[2][0]), float(p[2][1])) for p in self._z_pts]
        return None, 0.0, []

    def _check_j(self):
        if len(self._j_pts) < 6:
            return 0.0
        duration = self._j_pts[-1][0] - self._j_pts[0][0]
        if duration < 0.30:
            return 0.0

        coords = np.array([p[1] for p in self._j_pts], dtype=np.float32)
        scale = max(float(np.median([p[3] for p in self._j_pts])), 0.04)
        coords = (coords - coords[0]) / scale

        # Path length must show real deliberate movement
        diffs = np.diff(coords, axis=0)
        path_len = float(np.sum(np.linalg.norm(diffs, axis=1)))
        if path_len < 0.70:
            return 0.0

        # J: drops down to a bottom turning point, moves laterally, then hooks slightly up
        y = coords[:, 1]
        x = coords[:, 0]
        i_bot = int(np.argmax(y))
        if i_bot < 2 or i_bot >= len(coords) - 2:
            return 0.0

        drop = float(y[i_bot] - y[0])
        lat_curve = abs(float(x[-1] - x[i_bot]))
        hook_up = float(y[i_bot] - y[-1])

        if drop > 0.35 and lat_curve > 0.22 and hook_up > 0.06:
            score = min(1.0, 0.70 + 0.15 * min(1.0, drop / 0.6) + 0.15 * min(1.0, lat_curve / 0.45))
            return float(score)
        return 0.0

    def _check_z(self):
        if len(self._z_pts) < 8:
            return 0.0
        duration = self._z_pts[-1][0] - self._z_pts[0][0]
        if duration < 0.40:
            return 0.0

        coords = np.array([p[1] for p in self._z_pts], dtype=np.float32)
        scale = max(float(np.median([p[3] for p in self._z_pts])), 0.04)
        coords = (coords - coords[0]) / scale

        diffs = np.diff(coords, axis=0)
        path_len = float(np.sum(np.linalg.norm(diffs, axis=1)))
        if path_len < 1.05:
            return 0.0

        n = len(coords)
        best = 0.0
        # Search for 2 turning points i1 < i2 splitting into 3 Z-segments
        for i1 in range(2, n - 4):
            seg1 = coords[i1] - coords[0]
            dx1, dy1 = float(seg1[0]), float(seg1[1])
            if abs(dx1) < 0.30 or abs(dx1) < 1.35 * abs(dy1):
                continue
            for i2 in range(i1 + 2, n - 2):
                seg2 = coords[i2] - coords[i1]
                seg3 = coords[-1] - coords[i2]
                dx2, dy2 = float(seg2[0]), float(seg2[1])
                dx3, dy3 = float(seg3[0]), float(seg3[1])

                # Seg 2: opposite horizontal direction AND downward
                if dx2 * dx1 >= 0 or abs(dx2) < 0.25 or dy2 < 0.22:
                    continue
                # Seg 3: same horizontal direction as seg 1 AND mostly horizontal
                if dx3 * dx1 <= 0 or abs(dx3) < 0.30 or abs(dx3) < 1.35 * abs(dy3):
                    continue

                score = min(
                    1.0,
                    0.72
                    + 0.10 * min(1.0, abs(dx1) / 0.6)
                    + 0.10 * min(1.0, dy2 / 0.5)
                    + 0.08 * min(1.0, abs(dx3) / 0.6),
                )
                if score > best:
                    best = score
        return float(best)
