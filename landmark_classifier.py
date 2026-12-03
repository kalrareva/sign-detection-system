"""Background-invariant ASL alphabet classifier using MediaPipe 3D hand landmarks.

Operates purely on the 21 3D hand joint coordinates from MediaPipe, so it is
100% independent of background, lighting, and skin tone.
"""
import math
import numpy as np


def _v(pt):
    return np.array(pt, dtype=np.float32)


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


def _finger_ext(pts, mcp, pip, dip, tip, palm_len):
    """Return continuous extension score in [0, 1] (0=curled, 1=straight)."""
    a_pip = _angle_deg(pts[mcp], pts[pip], pts[dip])
    a_dip = _angle_deg(pts[pip], pts[dip], pts[tip])
    d_tip = _dist(pts[tip], pts[0]) / palm_len
    d_pip = _dist(pts[pip], pts[0]) / palm_len

    ang_score = np.clip((min(a_pip, a_dip) - 95.0) / 65.0, 0.0, 1.0)
    reach_score = np.clip((d_tip - d_pip * 0.95) / (0.45 * d_pip + 1e-4), 0.0, 1.0)
    return float(0.65 * ang_score + 0.35 * reach_score)


def _finger_hook(pts, mcp, pip, dip, tip, palm_len):
    """Return score in [0, 1] for a hooked finger (like ASL 'X')."""
    a_mcp = _angle_deg(pts[0], pts[mcp], pts[pip])
    a_pip = _angle_deg(pts[mcp], pts[pip], pts[dip])
    d_tip = _dist(pts[tip], pts[0]) / palm_len
    # Hooked: MCP fairly open (>120), PIP bent (55..135), tip not tucked into palm
    s_mcp = np.clip((a_mcp - 110.0) / 45.0, 0.0, 1.0)
    s_pip = np.clip(1.0 - abs(a_pip - 95.0) / 45.0, 0.0, 1.0)
    s_dist = np.clip((d_tip - 0.85) / 0.45, 0.0, 1.0)
    return float(s_mcp * s_pip * s_dist)


def classify_landmarks(landmarks_2d, world_landmarks_3d):
    """Return sorted list of (label, confidence) for the 21 MediaPipe landmarks."""
    pts = np.array(world_landmarks_3d, dtype=np.float32)
    lm2 = np.array(landmarks_2d, dtype=np.float32)

    palm_len = max(_dist(pts[0], pts[9]), 1e-4)

    # Finger extension scores [0..1]
    ext_i = _finger_ext(pts, 5, 6, 7, 8, palm_len)
    ext_m = _finger_ext(pts, 9, 10, 11, 12, palm_len)
    ext_r = _finger_ext(pts, 13, 14, 15, 16, palm_len)
    ext_p = _finger_ext(pts, 17, 18, 19, 20, palm_len)

    # Thumb extension & abduction
    a_thumb = _angle_deg(pts[2], pts[3], pts[4])
    thumb_straight = float(np.clip((a_thumb - 125.0) / 40.0, 0.0, 1.0))
    d_t_imcp = _dist(pts[4], pts[5]) / palm_len
    d_t_pmcp = _dist(pts[4], pts[17]) / palm_len
    thumb_out = float(np.clip((d_t_imcp - 0.45) / 0.45, 0.0, 1.0))
    thumb_across = float(np.clip(1.0 - (d_t_pmcp - 0.35) / 0.55, 0.0, 1.0))

    # Key normalized 3D distances
    d_t_itip = _dist(pts[4], pts[8]) / palm_len
    d_t_mtip = _dist(pts[4], pts[12]) / palm_len
    d_t_rtip = _dist(pts[4], pts[16]) / palm_len
    d_t_ptip = _dist(pts[4], pts[20]) / palm_len
    d_t_mpip = _dist(pts[4], pts[10]) / palm_len
    d_t_ipip = _dist(pts[4], pts[6]) / palm_len

    d_i_m = _dist(pts[8], pts[12]) / palm_len
    d_m_r = _dist(pts[12], pts[16]) / palm_len

    # 2D pointing direction of index finger (0->8 or 5->8)
    vec_i = lm2[8] - lm2[5]
    len_i = max(float(np.linalg.norm(vec_i)), 1e-4)
    dx_i, dy_i = float(vec_i[0] / len_i), float(vec_i[1] / len_i)
    pointing_side = float(np.clip((abs(dx_i) - abs(dy_i) + 0.15) / 0.5, 0.0, 1.0))
    pointing_down = float(np.clip((dy_i - 0.25) / 0.5, 0.0, 1.0))
    pointing_up = float(np.clip((-dy_i - 0.20) / 0.5, 0.0, 1.0))

    # Hook scores
    hook_i = _finger_hook(pts, 5, 6, 7, 8, palm_len)
    hook_m = _finger_hook(pts, 9, 10, 11, 12, palm_len)

    # Helpers for soft matching
    def up(x):
        return x

    def dn(x):
        return 1.0 - x

    def near(d, target=0.0, scale=0.35):
        return math.exp(-((d - target) / scale) ** 2)

    # Signed 2D cross product between (5->8) and (9->12) to detect crossed fingers (R)
    # Relative to palm orientation (wrist->5 vs wrist->17)
    palm_cross = float(
        (lm2[5][0] - lm2[0][0]) * (lm2[17][1] - lm2[0][1])
        - (lm2[5][1] - lm2[0][1]) * (lm2[17][0] - lm2[0][0])
    )
    tip_cross = float(
        (lm2[8][0] - lm2[5][0]) * (lm2[12][1] - lm2[9][1])
        - (lm2[8][1] - lm2[5][1]) * (lm2[12][0] - lm2[9][0])
    )
    is_crossed = 1.0 if (palm_cross * tip_cross < 0 and d_i_m < 0.35) else 0.0

    scores = {}

    # Fist family (all 4 fingers curled)
    fist = dn(ext_i) * dn(ext_m) * dn(ext_r) * dn(ext_p)
    scores["A"] = fist * thumb_straight * near(d_t_imcp, 0.55, 0.30) * (1.0 - 0.6 * thumb_across)
    scores["S"] = fist * near(d_t_ipip, 0.45, 0.30) * near(d_t_mpip, 0.45, 0.30) * (0.5 + 0.5 * thumb_across)
    scores["E"] = fist * near(d_t_itip, 0.45, 0.30) * near(d_t_mtip, 0.45, 0.30) * dn(thumb_out)
    scores["T"] = fist * near(d_t_ipip, 0.30, 0.22) * dn(thumb_out)
    scores["N"] = fist * near(d_t_mpip, 0.32, 0.22) * dn(thumb_out)
    scores["M"] = fist * near(_dist(pts[4], pts[14]) / palm_len, 0.32, 0.22) * dn(thumb_out)

    # 4 fingers up
    scores["B"] = up(ext_i) * up(ext_m) * up(ext_r) * up(ext_p) * near(d_i_m, 0.25, 0.22) * (0.4 + 0.6 * thumb_across)
    scores["space"] = up(ext_i) * up(ext_m) * up(ext_r) * up(ext_p) * thumb_out * near(d_i_m, 0.55, 0.35)

    # C and O (curved fingers)
    c_curve = hook_i * hook_m
    scores["C"] = (0.5 + 0.5 * c_curve) * dn(ext_i) * near(d_t_itip, 0.78, 0.32) * near(d_t_mtip, 0.80, 0.35)
    scores["O"] = dn(ext_i) * near(d_t_itip, 0.22, 0.24) * near(d_t_mtip, 0.30, 0.28)

    # 1 finger up (D, G, Q, X, I, Y, L)
    only_i = up(ext_i) * dn(ext_m) * dn(ext_r) * dn(ext_p)
    scores["D"] = only_i * pointing_up * near(d_t_mtip, 0.28, 0.28)
    scores["L"] = only_i * pointing_up * thumb_out * thumb_straight
    scores["G"] = only_i * pointing_side * (0.5 + 0.5 * thumb_straight)
    scores["Q"] = only_i * pointing_down * (0.5 + 0.5 * thumb_out)
    scores["X"] = hook_i * dn(ext_m) * dn(ext_r) * dn(ext_p) * dn(ext_i)

    only_p = dn(ext_i) * dn(ext_m) * dn(ext_r) * up(ext_p)
    scores["I"] = only_p * dn(thumb_out)
    scores["Y"] = only_p * thumb_out * thumb_straight

    # 2 fingers up (U, V, R, K, H, P)
    two_im = up(ext_i) * up(ext_m) * dn(ext_r) * dn(ext_p)
    scores["U"] = two_im * pointing_up * near(d_i_m, 0.22, 0.16) * (1.0 - 0.7 * is_crossed) * dn(thumb_out)
    scores["V"] = two_im * pointing_up * np.clip((d_i_m - 0.30) / 0.35, 0.0, 1.0) * (1.0 - 0.6 * near(d_t_mpip, 0.35, 0.22))
    scores["R"] = two_im * pointing_up * (0.15 + 0.85 * is_crossed) * near(d_i_m, 0.15, 0.18)
    scores["K"] = two_im * pointing_up * near(d_t_mpip, 0.38, 0.26) * np.clip((d_i_m - 0.22) / 0.30, 0.0, 1.0)
    scores["H"] = two_im * pointing_side * near(d_i_m, 0.25, 0.22)
    scores["P"] = two_im * pointing_down * near(d_t_mpip, 0.45, 0.35)

    # 3 fingers up (W, F)
    scores["W"] = up(ext_i) * up(ext_m) * up(ext_r) * dn(ext_p) * near(d_t_ptip, 0.35, 0.30)
    scores["F"] = dn(ext_i) * up(ext_m) * up(ext_r) * up(ext_p) * near(d_t_itip, 0.22, 0.24)

    # Convert scores to calibrated probabilities via temperature-scaled softmax
    labels = list(scores.keys())
    raw = np.array([max(0.0, float(scores[k])) for k in labels], dtype=np.float32)
    logits = raw * 7.0
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()

    order = np.argsort(-probs)
    return [(labels[i], round(float(probs[i]), 4)) for i in order]
