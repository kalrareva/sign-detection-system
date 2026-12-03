"""CLI helper to test a single image against the trained MobileNetV3 model
and (when a full hand is visible) the 3D landmark classifier.
"""
import argparse

import cv2
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from hand_utils import HandCropper
from landmark_classifier import classify_landmarks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?", default="D_test.jpg", help="Path to test image")
    ap.add_argument("--model", default="best_asl_mobilenet.pth", help="Path to checkpoint")
    args = ap.parse_args()

    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
    classes = checkpoint["classes"]
    size = checkpoint.get("img_size", 224)
    mean = checkpoint.get("mean", [0.485, 0.456, 0.406])
    std = checkpoint.get("std", [0.229, 0.224, 0.225])
    state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))

    if "classifier.3.weight" in state_dict or "mobilenet" in args.model.lower():
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
    else:
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(classes))

    model.load_state_dict(state_dict)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    bgr = cv2.imread(args.image)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    cropper = HandCropper(min_confidence=0.30, isolate_bg=False)
    det = cropper.detect(bgr)
    cropper.close()

    img_for_cnn = det["crop"] if det is not None else bgr
    rgb = cv2.cvtColor(img_for_cnn, cv2.COLOR_BGR2RGB)
    input_tensor = transform(Image.fromarray(rgb)).unsqueeze(0)

    with torch.inference_mode():
        probabilities = torch.softmax(model(input_tensor), dim=1)[0]
        top = probabilities.topk(min(3, len(classes)))

    print("==========================================")
    print(f"Image : {args.image}")
    print("CNN Top-3:")
    for prob, idx in zip(top.values, top.indices):
        print(f"  {classes[int(idx)]:8s} {float(prob) * 100:6.2f}%")

    if det is not None:
        lm_top = classify_landmarks(
            det["landmarks"],
            det["world_landmarks"],
            frame_aspect=det.get("frame_aspect", 1.0),
        )[:3]
        print("Landmark Top-3:")
        for lbl, prob in lm_top:
            print(f"  {lbl:8s} {prob * 100:6.2f}%")
    else:
        print("Landmark Top-3: (no full hand detected in image)")
    print("==========================================")


if __name__ == "__main__":
    main()
