"""Flask backend for the real-time ASL alphabet reader.

Run:  python app.py --model models/asl_resnet18.pth
Open: http://localhost:5000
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
from landmark_classifier import classify_landmarks

app = Flask(__name__)

STATE = {"model": None, "classes": [], "tf": None, "device": "cpu", "error": None, "mode": "cnn"}
CROPPER = None
LOCK = threading.Lock()  # MediaPipe and the model are used one request at a time


def load_model(path):
    ckpt = torch.load(path, map_location="cpu")
    classes = ckpt["classes"]
    size = ckpt.get("img_size", 224)  # 224x224 for MobileNet
    mean = ckpt.get("mean", [0.485, 0.456, 0.406])
    std = ckpt.get("std", [0.229, 0.224, 0.225])
    
    # Get state dictionary (handles both key names)
    state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict"))

    # Load MobileNetV3-Small architecture
    if "classifier.3.weight" in state_dict or "mobilenet" in str(path).lower():
        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, len(classes))
    else:
        # Fallback for resnet18 if ever used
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
        tf=transforms.Compose(
            [
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        ),
    )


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
    if STATE["mode"] == "cnn" and STATE["model"] is None:
        return jsonify(error=STATE["error"] or "Model not loaded"), 503

    frame = cv2.imdecode(np.frombuffer(request.get_data(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify(error="Could not decode image"), 400

    flip = request.args.get("flip") == "1"
    t0 = time.time()

    with LOCK:
        if flip:
            frame = cv2.flip(frame, 1)
        det = CROPPER.detect(frame)
        if det is None:
            return jsonify(hand=False, ms=round((time.time() - t0) * 1000))

        if STATE["mode"] == "landmarks":
            preds = classify_landmarks(det["landmarks"], det["world_landmarks"])
            top3 = [{"label": lbl, "confidence": conf} for lbl, conf in preds[:3]]
        else:
            rgb = cv2.cvtColor(det["crop"], cv2.COLOR_BGR2RGB)
            cv2.imwrite("debug_crop.jpg", det["crop"])
            x = STATE["tf"](Image.fromarray(rgb)).unsqueeze(0).to(STATE["device"])
            with torch.inference_mode():
                probs = torch.softmax(STATE["model"](x), dim=1)[0].cpu()

            top = probs.topk(min(3, len(STATE["classes"])))
            top3 = [
                {"label": STATE["classes"][i], "confidence": round(float(v), 4)}
                for v, i in zip(top.values, top.indices)
            ]

    # Always return coordinates in the *original* (unflipped) camera frame
    x1, y1, x2, y2 = det["box_norm"]
    lms = det["landmarks"]
    if flip:
        x1, x2 = 1 - x2, 1 - x1
        lms = [(1 - px, py) for px, py in lms]

    return jsonify(
        hand=True,
        label=top3[0]["label"],
        confidence=top3[0]["confidence"],
        top=top3,
        box=[x1, y1, x2, y2],
        landmarks=lms,
        ms=round((time.time() - t0) * 1000),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="best_asl_mobilenet.pth")
    ap.add_argument("--mode", choices=["cnn", "landmarks"], default="cnn",
                    help="cnn: use MobileNet/ResNet with background removal; landmarks: 3D MediaPipe landmark classifier")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    args = ap.parse_args()

    STATE["mode"] = args.mode
    CROPPER = HandCropper(margin=args.margin, isolate_bg=(args.mode == "cnn"))
    if args.mode == "landmarks":
        STATE["classes"] = list("ABCDEFGHIKLMNOPQRSTUVWXY") + ["space"]
        print("Landmark mode enabled (100% background-invariant 3D hand geometry)")
    else:
        try:
            load_model(args.model)
            print(f"Model loaded: {args.model} ({len(STATE['classes'])} classes, {STATE['device']})")
        except Exception as e:  # keep the UI up and show a helpful message
            STATE["error"] = f"Could not load model '{args.model}': {e}"
            print(STATE["error"])

    print(f"Open http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True)
