# SignScribe – Continuous Real-Time ASL Alphabet Reader

Continuous live webcam ASL alphabet reader powered by **Streamlit**, **streamlit-webrtc**, **MediaPipe HandLandmarker** (3D landmarks + motion tracking for `J` and `Z`), and **MobileNetV3-Small** (`best_asl_mobilenet.pth`).

```
sign-detection-system/
├── app.py                   Streamlit + WebRTC continuous live webcam app
├── hand_utils.py            MediaPipe HandCropper (IMAGE & VIDEO modes) + square cropping
├── landmark_classifier.py   3D hand landmark classifier + MotionSignDetector (J & Z)
├── best_asl_mobilenet.pth   Trained MobileNetV3-Small checkpoint (29 ASL classes)
├── collect_data.py          Record custom webcam training images
├── finetune.py              Fine-tune the CNN on custom webcam data
├── test_image.py            CLI helper to test a single image
├── SLS.ipynb                Colab training notebook
├── models/                  MediaPipe hand_landmarker.task
├── packages.txt             System libraries for Streamlit Cloud
└── requirements.txt         Python dependencies
```

## 1. Setup (Python 3.10 – 3.12)

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

## 2. Run the Continuous Live App

```bash
streamlit run app.py
```

Run locally:

```bash
streamlit run app.py
```

In the **Continuous Live Webcam** tab:
- **Continuous Live Stream (Cloud-Safe)** *(default)*: Uses `streamlit-camera-input-live` over HTTPS/WebSocket so continuous live detection works on Streamlit Cloud and behind firewalls without WebRTC STUN/TURN timeouts.
- **WebRTC Live Video (STUN + TURN)**: Uses `streamlit-webrtc` with Google STUN + OpenRelay TURN (and optional `TWILIO_ACCOUNT_SID` / `TWILIO_AUTH_TOKEN` in Streamlit Secrets).
- **Hybrid (Landmarks + CNN + Motion)** (default): Combines background-invariant 3D MediaPipe geometry with `best_asl_mobilenet.pth` and real-time motion tracking.
- **Landmark + Motion (No CNN)**: 100% lighting- and background-invariant 3D geometry.
- **CNN (MobileNet)**: Uses `best_asl_mobilenet.pth` directly with square-padded hand crops.
- **Dynamic letters `J` & `Z`**: Trace a **J** in the air with your pinky (from `I`-pose) or a **Z** with your index finger (from `D`-pose).
- **Hold-to-type**: Hold a steady sign until the progress bar completes to append the letter to the text box, then use **Space**, **Delete**, **Clear**, or **Speak**.

## 3. Fine-tuning (Optional)

If you want to adapt the MobileNet CNN further to your specific webcam and lighting:

```bash
python collect_data.py
python finetune.py --base-model best_asl_mobilenet.pth --custom-dir data/custom --out models/asl_mobilenet_ft.pth
```
