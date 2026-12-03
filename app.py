"""Streamlit UI for the ASL sign detection system.

Required project files:
- hand_utils.py
- landmark_classifier.py
- best_asl_mobilenet.pth (for CNN mode)

Run locally with: streamlit run app.py
"""

from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from hand_utils import DEFAULT_MARGIN, HandCropper
from landmark_classifier import classify_landmarks


st.set_page_config(
    page_title="ASL Sign Detection",
    page_icon="🤟",
    layout="wide",
)

MODEL_PATH_DEFAULT = "best_asl_mobilenet.pth"


@st.cache_resource
def load_cnn_model(model_path: str):
    """Load the user's trained MobileNet/ResNet checkpoint once."""
    checkpoint_path = Path(model_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. "
            "Upload/commit best_asl_mobilenet.pth to the repository root."
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    classes = checkpoint["classes"]
    image_size = checkpoint.get("img_size", 224)
    mean = checkpoint.get("mean", [0.485, 0.456, 0.406])
    std = checkpoint.get("std", [0.229, 0.224, 0.225])
    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint.get("state_dict"),
    )

    if state_dict is None:
        raise ValueError(
            "The checkpoint does not contain 'model_state_dict' or 'state_dict'."
        )

    # Match the architecture used by the existing Flask app.
    if "classifier.3.weight" in state_dict or "mobilenet" in checkpoint_path.name.lower():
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

    preprocessing = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    return model, classes, preprocessing, device


@st.cache_resource
def load_hand_cropper(margin: float, isolate_background: bool):
    """Create MediaPipe hand detector once per selected mode."""
    return HandCropper(
        margin=margin,
        isolate_bg=isolate_background,
    )


def predict_from_frame(frame_bgr, mode, model_bundle, cropper):
    """Detect one hand and return its prediction and crop."""
    detection = cropper.detect(frame_bgr)

    if detection is None:
        return None

    if mode == "Landmark rules":
        predictions = classify_landmarks(
            detection["landmarks"],
            detection["world_landmarks"],
        )
        top_predictions = [
            {"label": label, "confidence": confidence}
            for label, confidence in predictions[:3]
        ]
    else:
        model, classes, preprocessing, device = model_bundle
        crop_rgb = cv2.cvtColor(detection["crop"], cv2.COLOR_BGR2RGB)
        crop_image = Image.fromarray(crop_rgb)
        tensor = preprocessing(crop_image).unsqueeze(0).to(device)

        with torch.inference_mode():
            probabilities = torch.softmax(model(tensor), dim=1)[0].cpu()

        top = probabilities.topk(min(3, len(classes)))
        top_predictions = [
            {
                "label": classes[int(index)],
                "confidence": float(probability),
            }
            for probability, index in zip(top.values, top.indices)
        ]

    return {
        "top": top_predictions,
        "crop": detection["crop"],
        "raw_crop": detection["raw_crop"],
    }


# --------------------------- Page interface ---------------------------

st.title("🤟 ASL Sign Detection System")
st.caption(
    "Capture a hand sign with your camera and let the model predict the "
    "corresponding ASL alphabet."
)

with st.sidebar:
    st.header("Settings")
    selected_mode = st.selectbox(
        "Prediction mode",
        ["CNN (trained MobileNet)", "Landmark rules"],
        help=(
            "CNN mode uses your trained best_asl_mobilenet.pth model. "
            "Landmark rules mode uses the geometric classifier in "
            "landmark_classifier.py."
        ),
    )
    margin = st.slider(
        "Hand crop margin",
        min_value=0.05,
        max_value=0.50,
        value=float(DEFAULT_MARGIN),
        step=0.05,
    )
    mirror = st.checkbox(
        "Mirror captured image",
        value=False,
        help="Enable this if you want the captured image flipped like a mirror.",
    )
    model_path = st.text_input(
        "CNN model file",
        value=MODEL_PATH_DEFAULT,
        disabled=(selected_mode == "Landmark rules"),
    )

mode = "Landmark rules" if selected_mode == "Landmark rules" else "CNN"

model_bundle = None
if mode == "CNN":
    try:
        model_bundle = load_cnn_model(model_path)
        st.sidebar.success(
            f"Model loaded · {len(model_bundle[1])} classes · {model_bundle[3]}"
        )
    except Exception as error:
        st.error(f"Could not load the CNN model: {error}")
        st.info(
            "Check that the model file exists in the repository root and that "
            "its filename matches the value in the sidebar."
        )
        st.stop()
else:
    st.sidebar.success("Landmark classifier ready")

try:
    cropper = load_hand_cropper(
        float(margin),
        mode == "CNN",
    )
except Exception as error:
    st.error(f"Could not initialize MediaPipe hand detection: {error}")
    st.info(
        "Check packages.txt for the Linux libraries and confirm that "
        "hand_utils.py and the MediaPipe task model are available."
    )
    st.stop()

left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.subheader("Camera")
    camera_photo = st.camera_input(
        "Position your hand clearly in the frame, then take a picture.",
        key="asl_camera",
    )

with right:
    st.subheader("Prediction")
    if camera_photo is None:
        st.info("Your prediction will appear here after you capture an image.")
    else:
        try:
            pil_image = Image.open(camera_photo).convert("RGB")
            frame_rgb = np.array(pil_image)
            if mirror:
                frame_rgb = cv2.flip(frame_rgb, 1)
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

            with st.spinner("Detecting hand and predicting sign..."):
                result = predict_from_frame(
                    frame_bgr,
                    mode,
                    model_bundle,
                    cropper,
                )

            if result is None:
                st.warning(
                    "No hand detected. Keep your full hand inside the frame, "
                    "use good lighting, and try again."
                )
            else:
                best = result["top"][0]
                st.metric(
                    "Predicted sign",
                    str(best["label"]).upper(),
                    f"{best['confidence'] * 100:.1f}% confidence",
                )

                st.markdown("**Top predictions**")
                for item in result["top"]:
                    st.write(
                        f"**{str(item['label']).upper()}** — "
                        f"{item['confidence'] * 100:.1f}%"
                    )
                    st.progress(
                        max(0.0, min(1.0, float(item["confidence"])))
                    )

                st.markdown("**Detected hand crop**")
                crop_rgb = cv2.cvtColor(result["crop"], cv2.COLOR_BGR2RGB)
                st.image(crop_rgb, use_container_width=True)

        except Exception as error:
            st.error(f"Prediction failed: {error}")

st.divider()
st.caption(
    "Note: This version predicts from a captured camera image. "
    "It does not run continuous live video. Continuous webcam prediction "
    "requires a separate streaming component."
)
