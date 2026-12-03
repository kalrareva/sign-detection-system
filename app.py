"""Flask backend for SignScribe — continuous real-time ASL alphabet reader.

Run:
    python app.py
Open:
    http://127.0.0.1:5000
"""

import argparse
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from flask import Flask, jsonify, render_template, request
from PIL import Image
from torchvision import models, transforms

from hand_utils import DEFAULT_MARGIN, HandCropper
from landmark_classifier import MotionSignDetector, classify_landmarks

app = Flask(__name__)

STATE = {
    "model": None,
    "classes": [],
    "tf": None,
    "device": "cpu",
    "error": None,
    "mode": "hybrid",
}
CROPPER = None
MOTION = MotionSignDetector()
EMA_PROBS = {}
LAST_HAND_TS = 0.0
EMA_ALPHA = 0.45
LOCK = threading.Lock()


def load_model(path: str):
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    classes = ckpt["classes"]
    size = ckpt.get("img_size", 224)
    mean = ckpt.get("mean", [0.485, 0.456, 0.406])
    std = ckpt.get("std", [0.229, 0.224, 0.225])
    state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict"))
    if state_dict is None:
        raise ValueError("Checkpoint missing 'model_state_dict' or 'state_dict'.")

    if "classifier.3.weight" in state_dict or "mobilenet" in ckpt_path.name.lower():
        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, len(classes))
    else:
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(classes))

    model.load_state_dict(state_dict)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    STATE.update(
        model=model,
        classes=classes,
        device=device,
        error=None,
        tf=transforms.Compose(
            [
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        ),
    )


def _predict_cnn_dict(crop_bgr):
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    x = STATE["tf"](Image.fromarray(rgb)).unsqueeze(0).to(STATE["device"])
    with torch.inference_mode():
        probs = torch.softmax(STATE["model"](x), dim=1)[0].cpu().numpy()
    return {STATE["classes"][i]: float(probs[i]) for i in range(len(STATE["classes"]))}


def _fuse_predictions(det, mode: str):
    lm_list = classify_landmarks(
        det["landmarks"],
        det["world_landmarks"],
        frame_aspect=det.get("frame_aspect", 1.0),
    )
    if mode == "landmarks" or STATE["model"] is None:
        return dict(lm_list)

    cnn_dict = _predict_cnn_dict(det["crop"])
    if mode == "cnn":
        return cnn_dict

    # Hybrid: background-invariant 3D landmarks + MobileNet CNN tie-breaker.
    # Suppress single-frame static J/Z guesses from CNN so MotionSignDetector owns J & Z.
    lm_dict = dict(lm_list)
    fused = {}
    for lbl in set(lm_dict.keys()) | set(cnn_dict.keys()):
        if lbl in ("J", "Z"):
            continue
        p_lm = lm_dict.get(lbl, 0.0)
        p_cnn = cnn_dict.get(lbl, 0.0)
        if lbl == "del":
            fused[lbl] = 0.55 * p_cnn
        else:
            fused[lbl] = 0.68 * p_lm + 0.32 * p_cnn

    total = sum(fused.values()) or 1.0
    for lbl in fused:
        fused[lbl] /= total
    return fused


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify(
        model_loaded=STATE["mode"] == "landmarks" or STATE["model"] is not None,
        classes=STATE["classes"],
        device=STATE["device"],
        mode=STATE["mode"],
        error=STATE["error"],
    )


@app.post("/api/predict")
def predict():
    global LAST_HAND_TS, EMA_PROBS

    req_mode = request.args.get("mode", STATE["mode"])
    if req_mode not in ("hybrid", "landmarks", "cnn"):
        req_mode = STATE["mode"]

    if req_mode == "cnn" and STATE["model"] is None:
        return jsonify(error=STATE["error"] or "CNN model not loaded"), 503

    frame = cv2.imdecode(np.frombuffer(request.get_data(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify(error="Could not decode image"), 400

    flip = request.args.get("flip") == "1"
    t0 = time.monotonic()

    with LOCK:
        if flip:
            frame = cv2.flip(frame, 1)

        det = CROPPER.detect(frame, timestamp_ms=int(t0 * 1000))
        if det is None:
            if t0 - LAST_HAND_TS > 0.40:
                EMA_PROBS.clear()
                MOTION.reset()
            return jsonify(hand=False, ms=round((time.monotonic() - t0) * 1000))

        LAST_HAND_TS = t0

        motion_lbl, motion_conf, trail = (None, 0.0, [])
        if req_mode != "cnn":
            motion_lbl, motion_conf, trail = MOTION.update(
                t0,
                det["landmarks"],
                det["world_landmarks"],
                frame_aspect=det.get("frame_aspect", 1.0),
            )

        if motion_lbl is not None:
            top3 = [{"label": motion_lbl, "confidence": round(float(motion_conf), 4)}]
            is_motion = True
        else:
            is_motion = False
            cur = _fuse_predictions(det, req_mode)
            if not EMA_PROBS:
                EMA_PROBS = cur
            else:
                keys = set(EMA_PROBS.keys()) | set(cur.keys())
                EMA_PROBS = {
                    k: EMA_ALPHA * cur.get(k, 0.0) + (1.0 - EMA_ALPHA) * EMA_PROBS.get(k, 0.0)
                    for k in keys
                }
            sorted_preds = sorted(EMA_PROBS.items(), key=lambda item: -item[1])
            top3 = [
                {"label": lbl, "confidence": round(float(conf), 4)}
                for lbl, conf in sorted_preds[:3]
            ]

    x1, y1, x2, y2 = det["box_norm"]
    lms = det["landmarks"]
    if flip:
        x1, x2 = 1.0 - x2, 1.0 - x1
        lms = [(1.0 - px, py) for px, py in lms]
        trail = [(1.0 - px, py) for px, py in trail]

    return jsonify(
        hand=True,
        motion=is_motion,
        label=top3[0]["label"],
        confidence=top3[0]["confidence"],
        top=top3,
        box=[x1, y1, x2, y2],
        landmarks=lms,
        trail=trail,
        ms=round((time.monotonic() - t0) * 1000),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="best_asl_mobilenet.pth")
    ap.add_argument(
        "--mode",
        choices=["hybrid", "landmarks", "cnn"],
        default="hybrid",
        help="hybrid: 3D landmarks + MobileNet CNN + motion; landmarks: 3D geometry + motion; cnn: MobileNet only",
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    ap.add_argument("--isolate-bg", action="store_true", help="Enable GrabCut background removal for CNN")
    args = ap.parse_args()

    STATE["mode"] = args.mode
    CROPPER = HandCropper(
        margin=args.margin,
        min_confidence=0.32,
        isolate_bg=args.isolate_bg,
        video_mode=True,
    )

    if args.mode == "landmarks":
        STATE["classes"] = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["space"]
        print("Landmark + Motion mode enabled (100% background-invariant)")
    else:
        try:
            load_model(args.model)
            print(f"Model loaded: {args.model} ({len(STATE['classes'])} classes, {STATE['device']})")
        except Exception as e:
            STATE["error"] = f"Could not load model '{args.model}': {e}"
            print(STATE["error"])
            if args.mode == "hybrid":
                print("Falling back to Landmark + Motion mode until model is available.")
                STATE["mode"] = "landmarks"

    print(f"Open http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True)
