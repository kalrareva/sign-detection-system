"""Streamlit continuous real-time ASL sign detection app.

Supports two continuous live webcam modes:
1. Continuous Live Stream (camera-input-live): works reliably behind cloud
   firewalls & NATs (e.g. Streamlit Community Cloud) with zero WebRTC/STUN/TURN setup.
2. WebRTC Live Video (streamlit-webrtc): smooth low-latency streaming with
   STUN + TURN relay support (OpenRelay / Twilio).

Run locally:
    streamlit run app.py
"""

import html
import os
import threading
import time
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

try:
    from camera_input_live import camera_input_live
except ImportError:
    camera_input_live = None

try:
    from streamlit_webrtc import RTCConfiguration, WebRtcMode, webrtc_streamer
except ImportError:
    RTCConfiguration = WebRtcMode = webrtc_streamer = None

from hand_utils import DEFAULT_MARGIN, HandCropper, draw_hand_annotations
from landmark_classifier import MotionSignDetector, classify_landmarks

st.set_page_config(
    page_title="SignScribe · Continuous ASL Reader",
    page_icon="🤟",
    layout="wide",
)

# Keep top title clear of the Streamlit Cloud toolbar
st.markdown(
    "<style>.block-container { padding-top: 2.2rem; }</style>",
    unsafe_allow_html=True,
)

MODEL_PATH_DEFAULT = "best_asl_mobilenet.pth"


def get_ice_servers():
    """Return STUN/TURN ICE servers (Twilio if configured in secrets/env, else Google STUN + OpenRelay TURN)."""
    sid = os.environ.get("TWILIO_ACCOUNT_SID")
    token = os.environ.get("TWILIO_AUTH_TOKEN")
    if not (sid and token):
        try:
            sid = st.secrets.get("TWILIO_ACCOUNT_SID")
            token = st.secrets.get("TWILIO_AUTH_TOKEN")
        except Exception:
            sid = token = None

    if sid and token:
        try:
            from streamlit_webrtc import get_twilio_ice_servers

            return get_twilio_ice_servers(
                twilio_sid=sid,
                twilio_token=token,
            )
        except Exception:
            pass

    return [
        {"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]},
        {
            "urls": [
                "stun:openrelay.metered.ca:80",
                "turn:openrelay.metered.ca:80",
                "turn:openrelay.metered.ca:443",
                "turns:openrelay.metered.ca:443",
            ],
            "username": "openrelayproject",
            "credential": "openrelayproject",
        },
    ]


@st.cache_resource
def load_cnn_model(model_path: str):
    """Load the trained MobileNetV3 / ResNet18 checkpoint once."""
    checkpoint_path = Path(model_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. "
            "Place best_asl_mobilenet.pth in the repository root."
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
        raise ValueError("Checkpoint missing 'model_state_dict' or 'state_dict'.")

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
def load_image_cropper(margin: float, isolate_bg: bool):
    """Cached IMAGE-mode MediaPipe hand detector."""
    return HandCropper(
        margin=margin,
        min_confidence=0.30,
        isolate_bg=isolate_bg,
        video_mode=False,
    )


def _predict_cnn_probs(crop_bgr, model_bundle, flip_cnn=False):
    model, classes, preprocessing, device = model_bundle
    if flip_cnn:
        crop_bgr = cv2.flip(crop_bgr, 1)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    tensor = preprocessing(Image.fromarray(crop_rgb)).unsqueeze(0).to(device)
    with torch.inference_mode():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    return {classes[i]: float(probs[i]) for i in range(len(classes))}


def fuse_predictions(detection, mode, model_bundle, flip_cnn=False):
    """Compute a sorted list of (label, prob) from landmarks, CNN, or both."""
    lm_list = classify_landmarks(
        detection["landmarks"],
        detection["world_landmarks"],
        frame_aspect=detection.get("frame_aspect", 1.0),
    )
    if mode == "Landmark + Motion (No CNN)" or model_bundle is None:
        return lm_list

    cnn_dict = _predict_cnn_probs(detection["crop"], model_bundle, flip_cnn=flip_cnn)
    if mode == "CNN (MobileNet)":
        return sorted(cnn_dict.items(), key=lambda x: -x[1])

    # Hybrid mode: background-invariant 3D landmarks + MobileNet CNN tie-breaker.
    # Static J/Z from single-frame CNN are suppressed so MotionSignDetector handles them.
    lm_dict = dict(lm_list)
    fused = {}
    all_labels = set(lm_dict.keys()) | set(cnn_dict.keys())
    for lbl in all_labels:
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
    return sorted(fused.items(), key=lambda x: -x[1])


class SignStreamPipeline:
    """Shared thread-safe continuous detection, EMA smoothing & hold-to-type state."""

    def __init__(self, video_mode=True):
        self._lock = threading.Lock()
        self._video_mode = video_mode
        self._cropper = None
        self._cropper_cfg = None
        self._motion = MotionSignDetector()
        self._model_bundle = None

        self.mode = "Hybrid (Landmarks + CNN + Motion)"
        self.threshold = 0.60
        self.hold_seconds = 0.70
        self.margin = float(DEFAULT_MARGIN)
        self.isolate_bg = False
        self.mirror_preview = True
        self.flip_cnn = False
        self.show_skeleton = True
        self.ema_alpha = 0.45

        self._ema_probs = {}
        self._hold_label = None
        self._hold_start = 0.0
        self._locked_label = None
        self._gap_start = None
        self._last_hand_ts = 0.0
        self._fps_t0 = time.monotonic()
        self._fps_frames = 0

        self.text = ""
        self.last_committed = None
        self.commit_count = 0
        self.snapshot = {
            "hand": False,
            "label": "–",
            "confidence": 0.0,
            "top3": [],
            "hold_progress": 0.0,
            "hint": "Show your hand in the camera",
            "fps": 0.0,
        }

    def configure(
        self,
        *,
        mode,
        model_bundle,
        threshold,
        hold_seconds,
        margin,
        isolate_bg,
        mirror_preview,
        flip_cnn,
        show_skeleton,
    ):
        with self._lock:
            self.mode = mode
            self._model_bundle = model_bundle
            self.threshold = float(threshold)
            self.hold_seconds = float(hold_seconds)
            self.margin = float(margin)
            self.isolate_bg = bool(isolate_bg)
            self.mirror_preview = bool(mirror_preview)
            self.flip_cnn = bool(flip_cnn)
            self.show_skeleton = bool(show_skeleton)

    def edit_text(self, action: str, value: str = ""):
        with self._lock:
            if action == "space":
                self.text += " "
            elif action == "backspace":
                self.text = self.text[:-1]
            elif action == "clear":
                self.text = ""
            elif action == "set":
                self.text = value

    def get_ui_state(self):
        with self._lock:
            return dict(self.snapshot), self.text, self.commit_count, self.last_committed

    def _ensure_cropper(self, margin: float, isolate_bg: bool):
        cfg = (round(margin, 2), bool(isolate_bg))
        if self._cropper is None or self._cropper_cfg != cfg:
            if self._cropper is not None:
                self._cropper.close()
            self._cropper = HandCropper(
                margin=margin,
                min_confidence=0.32,
                isolate_bg=isolate_bg,
                video_mode=self._video_mode,
            )
            self._cropper_cfg = cfg

    def _commit(self, label: str):
        if label == "space":
            self.text += " "
        elif label == "del":
            self.text = self.text[:-1]
        elif label != "nothing":
            self.text += label
        self.last_committed = label
        self.commit_count += 1

    def _mark_gap(self, now: float):
        if self._gap_start is None:
            self._gap_start = now
        if now - self._gap_start > 0.45:
            self._locked_label = None

    def process_bgr(self, bgr: np.ndarray) -> np.ndarray:
        """Process one BGR frame, update state, and return annotated BGR frame."""
        now = time.monotonic()
        img = bgr.copy()

        with self._lock:
            mirror = self.mirror_preview
            flip_cnn = self.flip_cnn
            mode = self.mode
            model_bundle = self._model_bundle
            threshold = self.threshold
            hold_seconds = self.hold_seconds
            show_skeleton = self.show_skeleton
            margin = self.margin
            isolate_bg = self.isolate_bg
            alpha = self.ema_alpha

            if mirror:
                img = cv2.flip(img, 1)

            self._ensure_cropper(margin, isolate_bg)
            det = self._cropper.detect(img, timestamp_ms=int(now * 1000))

            trail = []
            if det is None:
                if now - self._last_hand_ts > 0.45:
                    self._ema_probs.clear()
                    self._motion.reset()
                self._hold_label = None
                self._mark_gap(now)
                label, conf, top3, progress = "–", 0.0, [], 0.0
                hint = "No hand detected"
                hand_found = False
            else:
                hand_found = True
                self._last_hand_ts = now

                motion_lbl, motion_conf, trail = (None, 0.0, [])
                if mode != "CNN (MobileNet)":
                    motion_lbl, motion_conf, trail = self._motion.update(
                        now,
                        det["landmarks"],
                        det["world_landmarks"],
                        frame_aspect=det.get("frame_aspect", 1.0),
                    )

                if motion_lbl is not None:
                    label = motion_lbl
                    conf = motion_conf
                    top3 = [{"label": label, "confidence": conf}]
                    self._commit(label)
                    self._locked_label = label
                    self._hold_label = None
                    self._gap_start = None
                    progress = 1.0
                    hint = f"Motion sign '{label}' added!"
                else:
                    raw_preds = fuse_predictions(
                        det,
                        mode,
                        model_bundle,
                        flip_cnn=(flip_cnn != mirror),
                    )
                    cur = dict(raw_preds)
                    if not self._ema_probs:
                        self._ema_probs = cur
                    else:
                        keys = set(self._ema_probs.keys()) | set(cur.keys())
                        self._ema_probs = {
                            k: alpha * cur.get(k, 0.0) + (1.0 - alpha) * self._ema_probs.get(k, 0.0)
                            for k in keys
                        }

                    sorted_preds = sorted(self._ema_probs.items(), key=lambda x: -x[1])
                    label, conf = sorted_preds[0]
                    top3 = [
                        {"label": l, "confidence": round(float(c), 4)}
                        for l, c in sorted_preds[:3]
                    ]

                    if conf < threshold or label == "nothing":
                        self._hold_label = None
                        self._mark_gap(now)
                        progress = 0.0
                        hint = "Adjust hand or hold steady…"
                    else:
                        self._gap_start = None
                        if label == self._locked_label:
                            self._hold_label = None
                            progress = 0.0
                            hint = f"Added '{label}' — change sign or lower hand to repeat"
                        else:
                            if self._hold_label != label:
                                self._hold_label = label
                                self._hold_start = now
                            progress = min(1.0, (now - self._hold_start) / max(hold_seconds, 0.1))
                            hint = f"Hold '{label}' steady…"
                            if progress >= 1.0:
                                self._commit(label)
                                self._locked_label = label
                                self._hold_label = None
                                hint = f"Added '{label}'!"

            self._fps_frames += 1
            dt = now - self._fps_t0
            fps = self.snapshot["fps"]
            if dt >= 0.5:
                fps = self._fps_frames / dt
                self._fps_frames = 0
                self._fps_t0 = now

            self.snapshot = {
                "hand": hand_found,
                "label": label,
                "confidence": float(conf),
                "top3": top3,
                "hold_progress": float(progress),
                "hint": hint,
                "fps": float(fps),
            }

        box_color = (
            (34, 211, 182)
            if (hand_found and conf >= threshold and label != "nothing")
            else (71, 179, 255)
        )
        draw_hand_annotations(
            img,
            det,
            show_skeleton=show_skeleton,
            box_color=box_color,
            trail_points=trail,
        )

        hud_text = (
            f"{label}  {conf * 100:.0f}%   |   {fps:.1f} fps"
            if hand_found
            else f"No hand   |   {fps:.1f} fps"
        )
        cv2.rectangle(img, (10, 10), (320, 50), (15, 20, 34), -1)
        cv2.putText(
            img,
            hud_text,
            (20, 37),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (235, 242, 255),
            2,
            cv2.LINE_AA,
        )
        if hand_found and progress > 0:
            bar_w = int(310 * progress)
            cv2.rectangle(img, (10, 52), (10 + bar_w, 58), (34, 211, 182), -1)

        return img


class ASLVideoProcessor(SignStreamPipeline):
    """WebRTC adapter wrapping SignStreamPipeline."""

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        bgr = frame.to_ndarray(format="bgr24")
        annotated = self.process_bgr(bgr)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


def pretty_label(lbl: str) -> str:
    if lbl == "space":
        return "␣ (space)"
    if lbl == "del":
        return "⌫ (del)"
    if lbl == "nothing":
        return "–"
    return str(lbl).upper()


def speak_browser_tts(text: str):
    safe_text = html.escape(text.lower()).replace("'", "\\'")
    components.html(
        f"""
        <script>
        if ('speechSynthesis' in window) {{
            window.speechSynthesis.cancel();
            const u = new SpeechSynthesisUtterance('{safe_text}');
            window.speechSynthesis.speak(u);
        }}
        </script>
        """,
        height=0,
    )


def render_prediction_and_text(pipeline: SignStreamPipeline, key_prefix: str):
    """Render live prediction metrics, top-3 list, and typed text editor."""
    snap, current_text, _, _ = pipeline.get_ui_state()
    m1, m2, m3 = st.columns(3)
    m1.metric("Detected Sign", pretty_label(snap["label"]))
    m2.metric("Confidence", f"{snap['confidence'] * 100:.0f}%")
    m3.metric("Speed", f"{snap['fps']:.1f} fps")

    st.progress(max(0.0, min(1.0, snap["hold_progress"])), text=snap["hint"])

    if snap["top3"]:
        st.markdown("**Top predictions**")
        for item in snap["top3"]:
            lbl = pretty_label(item["label"])
            pct = item["confidence"]
            st.write(f"**{lbl}** — {pct * 100:.1f}%")

    st.divider()
    text_key = f"{key_prefix}_text_display"
    last_key = f"{key_prefix}_last_text"
    if current_text != st.session_state.get(last_key):
        st.session_state[text_key] = current_text
        st.session_state[last_key] = current_text

    edited = st.text_area(
        "Typed text",
        height=120,
        key=text_key,
        placeholder="Signs you hold (or trace for J / Z) appear here continuously…",
    )
    if edited != current_text:
        pipeline.edit_text("set", edited)
        st.session_state[last_key] = edited

    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Space", key=f"{key_prefix}_sp", use_container_width=True):
        pipeline.edit_text("space")
        st.rerun()
    if b2.button("⌫ Delete", key=f"{key_prefix}_bs", use_container_width=True):
        pipeline.edit_text("backspace")
        st.rerun()
    if b3.button("Clear", key=f"{key_prefix}_cl", use_container_width=True):
        pipeline.edit_text("clear")
        st.rerun()
    if b4.button("🔊 Speak", key=f"{key_prefix}_tts", use_container_width=True):
        if current_text.strip():
            speak_browser_tts(current_text)


# --------------------------- Sidebar settings ---------------------------

st.title("🤟 SignScribe · Continuous ASL Detection")
st.caption(
    "Real-time continuous ASL alphabet reader with 3D MediaPipe landmarks, "
    "dynamic motion tracking (J & Z), and MobileNetV3 fusion."
)

with st.sidebar:
    st.header("Settings")
    stream_backend = st.radio(
        "Camera streaming mode",
        [
            "Continuous Live Stream (Cloud-Safe)",
            "WebRTC Live Video (STUN + TURN)",
        ],
        help=(
            "'Continuous Live Stream' works over HTTPS without WebRTC STUN/TURN "
            "and avoids firewall connection timeouts on Streamlit Cloud."
        ),
    )
    debounce_ms = st.slider(
        "Stream refresh interval (ms)",
        min_value=100,
        max_value=500,
        value=180,
        step=20,
        disabled=(stream_backend != "Continuous Live Stream (Cloud-Safe)"),
        help="Lower values give faster continuous updates in Cloud-Safe stream mode.",
    )
    selected_mode = st.selectbox(
        "Prediction mode",
        [
            "Hybrid (Landmarks + CNN + Motion)",
            "Landmark + Motion (No CNN)",
            "CNN (MobileNet)",
        ],
        help=(
            "Hybrid combines background-invariant 3D landmarks with your trained "
            "MobileNet CNN and continuous J/Z motion tracking."
        ),
    )
    threshold = st.slider("Min confidence", 0.35, 0.95, 0.60, 0.05)
    hold_seconds = st.slider("Hold time to type (s)", 0.3, 1.5, 0.7, 0.1)
    margin = st.slider("Hand crop margin", 0.10, 0.45, float(DEFAULT_MARGIN), 0.05)
    mirror_preview = st.checkbox("Mirror camera (selfie view)", value=True)
    flip_cnn = st.checkbox(
        "Flip hand for CNN (left/right adjust)",
        value=False,
        help="Toggle if CNN confuses left vs right hands.",
    )
    show_skeleton = st.checkbox("Show hand skeleton overlay", value=True)
    isolate_bg = st.checkbox(
        "Isolate hand background (GrabCut)",
        value=False,
        help="Leave off when using best_asl_mobilenet.pth (trained on natural backgrounds).",
    )
    model_path = st.text_input(
        "CNN model path",
        value=MODEL_PATH_DEFAULT,
        disabled=(selected_mode == "Landmark + Motion (No CNN)"),
    )

model_bundle = None
if selected_mode != "Landmark + Motion (No CNN)":
    try:
        model_bundle = load_cnn_model(model_path)
        st.sidebar.success(
            f"CNN loaded · {len(model_bundle[1])} classes · {model_bundle[3]}"
        )
    except Exception as error:
        if selected_mode == "CNN (MobileNet)":
            st.error(f"Could not load CNN model: {error}")
            st.stop()
        st.sidebar.warning(
            f"CNN unavailable ({error}). Running Landmark + Motion mode."
        )
        selected_mode = "Landmark + Motion (No CNN)"
else:
    st.sidebar.success("Landmark + Motion classifier ready")


# --------------------------- Main Tabs ---------------------------

tab_live, tab_image = st.tabs(["🎥 Continuous Live Webcam", "🖼️ Test Single Image"])

with tab_live:
    col_cam, col_panel = st.columns([1.25, 0.95], gap="large")

    if stream_backend == "Continuous Live Stream (Cloud-Safe)":
        if "cloud_pipeline" not in st.session_state:
            st.session_state["cloud_pipeline"] = SignStreamPipeline(video_mode=True)
        cloud_pipeline: SignStreamPipeline = st.session_state["cloud_pipeline"]
        cloud_pipeline.configure(
            mode=selected_mode,
            model_bundle=model_bundle,
            threshold=threshold,
            hold_seconds=hold_seconds,
            margin=margin,
            isolate_bg=isolate_bg,
            mirror_preview=mirror_preview,
            flip_cnn=flip_cnn,
            show_skeleton=show_skeleton,
        )

        with col_cam:
            st.subheader("Live Camera")
            if camera_input_live is None:
                st.error(
                    "`streamlit-camera-input-live` is not installed. "
                    "Install it or switch to WebRTC mode."
                )
            else:
                live_img = camera_input_live(
                    debounce=debounce_ms,
                    show_controls=True,
                    key="asl_live_stream",
                )
                if live_img is not None:
                    raw_bytes = live_img.getvalue()
                    arr = np.frombuffer(raw_bytes, np.uint8)
                    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if bgr is not None:
                        annotated_bgr = cloud_pipeline.process_bgr(bgr)
                        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                        st.image(
                            annotated_rgb,
                            caption="Detected hand & live prediction",
                            use_container_width=True,
                        )
                else:
                    st.info("Allow camera access above to start continuous sign detection.")

            st.caption(
                "Tip: Hold a sign steady until the bar fills to type it. "
                "Draw **J** with your pinky or **Z** with your index finger in the air!"
            )

        with col_panel:
            st.subheader("Live Prediction & Text")
            render_prediction_and_text(cloud_pipeline, key_prefix="cloud")

    else:
        with col_cam:
            st.subheader("Live Camera (WebRTC)")
            if webrtc_streamer is None:
                st.error("`streamlit-webrtc` is not installed.")
                webrtc_ctx = None
            else:
                rtc_config = RTCConfiguration({"iceServers": get_ice_servers()})
                webrtc_ctx = webrtc_streamer(
                    key="asl-continuous-stream",
                    mode=WebRtcMode.SENDRECV,
                    rtc_configuration=rtc_config,
                    media_stream_constraints={
                        "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
                        "audio": False,
                    },
                    video_processor_factory=ASLVideoProcessor,
                    async_processing=True,
                )
                if webrtc_ctx.video_processor is not None:
                    webrtc_ctx.video_processor.configure(
                        mode=selected_mode,
                        model_bundle=model_bundle,
                        threshold=threshold,
                        hold_seconds=hold_seconds,
                        margin=margin,
                        isolate_bg=isolate_bg,
                        mirror_preview=mirror_preview,
                        flip_cnn=flip_cnn,
                        show_skeleton=show_skeleton,
                    )
            st.caption(
                "If WebRTC hangs behind a firewall/NAT, switch **Camera streaming mode** "
                "in the sidebar to **Continuous Live Stream (Cloud-Safe)**."
            )

        with col_panel:
            st.subheader("Live Prediction & Text")

            def render_webrtc_panel():
                if webrtc_ctx is None or webrtc_ctx.video_processor is None:
                    st.info(
                        "Click **START** above and allow camera access for continuous detection."
                    )
                    return
                render_prediction_and_text(webrtc_ctx.video_processor, key_prefix="webrtc")

            if hasattr(st, "fragment"):
                @st.fragment(run_every=0.25)
                def _auto_panel():
                    render_webrtc_panel()

                _auto_panel()
            else:
                render_webrtc_panel()
                if webrtc_ctx is not None and webrtc_ctx.state.playing:
                    time.sleep(0.25)
                    st.rerun()

with tab_image:
    st.subheader("Test on an uploaded image")
    uploaded = st.file_uploader("Upload a hand image (JPG / PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
        frame_rgb = np.array(pil_img)
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        cropper = load_image_cropper(margin, isolate_bg)
        det = cropper.detect(frame_bgr)

        c1, c2 = st.columns(2)
        if det is None:
            c1.image(
                frame_rgb,
                caption="Uploaded image (MediaPipe could not locate full hand)",
                use_container_width=True,
            )
            if model_bundle is not None:
                cnn_preds = sorted(
                    _predict_cnn_probs(frame_bgr, model_bundle, flip_cnn=flip_cnn).items(),
                    key=lambda x: -x[1],
                )
                c2.warning("Using full-image CNN fallback because hand landmarks were not detected.")
                c2.metric("Predicted Sign", pretty_label(cnn_preds[0][0]), f"{cnn_preds[0][1]*100:.1f}%")
                for lbl, conf in cnn_preds[:3]:
                    c2.write(f"**{pretty_label(lbl)}** — {conf*100:.1f}%")
            else:
                c2.warning("No hand detected. Keep the full hand and wrist visible in good lighting.")
        else:
            preds = fuse_predictions(det, selected_mode, model_bundle, flip_cnn=flip_cnn)
            annotated = draw_hand_annotations(frame_bgr.copy(), det, show_skeleton=show_skeleton)
            c1.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Detected Hand", use_container_width=True)
            c2.metric("Predicted Sign", pretty_label(preds[0][0]), f"{preds[0][1]*100:.1f}%")
            for lbl, conf in preds[:3]:
                c2.write(f"**{pretty_label(lbl)}** — {conf*100:.1f}%")
                c2.progress(max(0.0, min(1.0, float(conf))))
