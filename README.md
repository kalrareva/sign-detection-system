# SignScribe – real-time ASL alphabet reader

Webcam → MediaPipe hand detection → crop → ResNet18 → letters → text (with speech output).

```
asl-app/
├── app.py            Flask server (loads the model, /api/predict)
├── hand_utils.py     hand detection + cropping (shared everywhere)
├── collect_data.py   record your own webcam training images
├── finetune.py       fine-tune the model on your own images
├── templates/index.html, static/style.css, static/app.js   the web UI
├── models/           put asl_resnet18.pth here
└── requirements.txt
```

## 1. Setup (Python 3.9 – 3.12)

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

Copy `asl_resnet18.pth` (from the Colab notebook) into `models/`.
The first run also downloads a small MediaPipe hand model (`models/hand_landmarker.task`, ~8 MB), so you need internet once.

## 2. Run the app

```bash
python app.py --model models/asl_resnet18.pth
```

Open http://localhost:5000, click **Start camera**, allow camera access, and hold a sign steady.
The ring around the letter fills up; when it completes, the letter is added to the text box.

Controls: Space / Delete / Clear / Copy / Speak buttons, min-confidence and hold-time sliders,
skeleton overlay, beep, and a "flip frame" option (try it if the model seems to confuse left/right hands).
The dataset's special classes work too: signing `space` adds a space, `del` removes a character.

## 3. If it works worse on your webcam than in Colab (very common)

The Kaggle dataset has near-identical backgrounds and lighting, so the model must be adapted to *your* conditions:

```bash
python collect_data.py                       # record 15-20 s per letter (TAB = start/stop)
python finetune.py --kaggle-dir <path to asl_alphabet_train/asl_alphabet_train>
python app.py --model models/asl_resnet18_ft.pth
```

For an honest score, record a second session in a different spot/lighting and pass it as `--val-dir data/custom_val`
(use `collect_data.py --out data/custom_val`).

## Troubleshooting

| Problem | Fix |
|---|---|
| "Could not load model" banner | Check the path given to `--model` |
| Camera does not start | Use `http://localhost:5000` (not an IP address), allow camera permission, close other apps using the camera |
| Slow / laggy | Close other apps; lower the video load by using a GPU build of PyTorch if you have one |
| `mediapipe` install error | Use Python 3.9–3.12 (64-bit) and run `pip install --upgrade pip` first |
| "Could not download the hand model" | The first run downloads `models/hand_landmarker.task` (~8 MB). Download it manually from the URL shown in the error and put it in `models/` |
| Letters flicker | Raise min-confidence or hold time; improve lighting; record data with `collect_data.py` |
| J and Z never work | They are motion signs; a single-frame model can only guess them |
| Confuses M/N/S/T or A/E | Normal for image-only models; more of your own data per letter helps most |
