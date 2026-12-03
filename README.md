# SignScribe – Continuous Real-Time ASL Alphabet Reader

Continuous real-time webcam ASL alphabet reader with the **SignScribe** web UI (`http://127.0.0.1:5000`), powered by **Flask**, **MediaPipe HandLandmarker** (3D landmarks + motion tracking for `J` and `Z`), and **MobileNetV3-Small** (`best_asl_mobilenet.pth`).

```
sign-detection-system/
├── app.py                   Flask backend (/api/predict with Hybrid, Landmarks+Motion, CNN modes)
├── hand_utils.py            MediaPipe HandCropper (VIDEO & IMAGE modes) + square cropping
├── landmark_classifier.py   3D hand landmark classifier + MotionSignDetector (J & Z)
├── best_asl_mobilenet.pth   Trained MobileNetV3-Small checkpoint (29 ASL classes)
├── templates/index.html     SignScribe web UI
├── static/app.js, style.css Webcam streaming, progress ring, skeleton & motion trail overlay
├── collect_data.py          Record custom webcam training images
├── finetune.py              Fine-tune the CNN on custom webcam data
├── test_image.py            CLI helper to test a single image
├── SLS.ipynb                Colab training notebook
├── models/                  MediaPipe hand_landmarker.task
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
python app.py
```

Open **http://127.0.0.1:5000**, click **Start camera**, allow camera access, and sign continuously:
- **Hybrid (Landmarks + CNN + Motion)** *(default)*: Combines background-invariant 3D MediaPipe geometry with `best_asl_mobilenet.pth` and real-time motion tracking.
- **Landmarks + Motion (Background-invariant)**: Pure 3D hand geometry + `J`/`Z` motion tracking.
- **CNN (MobileNet only)**: Uses `best_asl_mobilenet.pth` with square-padded hand crops.
- **Dynamic letters `J` & `Z`**: Trace a **J** in the air with your pinky (from `I`-pose) or a **Z** with your index finger (from `D`-pose).
- **Hold-to-type**: Hold a steady sign until the circular ring fills to type it into the Text box, then use **Space**, **Delete**, **Clear**, **Copy**, or **Speak**.

## 3. Fine-tuning (Optional)

If you want to adapt the MobileNet CNN further to your specific webcam and lighting:

```bash
python collect_data.py
python finetune.py --base-model best_asl_mobilenet.pth --custom-dir data/custom --out models/asl_mobilenet_ft.pth
python app.py --model models/asl_mobilenet_ft.pth
```
