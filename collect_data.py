"""Record your own training images from the webcam, cropped around your hand
exactly the way the web app crops them.

Run:   python collect_data.py
Keys:  a-z   choose the letter you are about to sign
       1     choose "space"      2  choose "del"
       TAB   start / stop recording (about 7 images per second)
       ESC   quit
Images are saved to data/custom/<LETTER>/ (200x200 JPEG).

Tips: record each letter for ~15-20 seconds, moving your hand a little (closer,
farther, slight rotation), and change lighting/background between sessions.
"""
import argparse
import time
from pathlib import Path

import cv2

from hand_utils import DEFAULT_MARGIN, HandCropper

SIZE = 200  # same as the Kaggle ASL Alphabet images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/custom")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--interval", type=float, default=0.14, help="seconds between saved frames")
    ap.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    ap.add_argument("--flip", action="store_true", help="flip frames like 'Flip frame for the model' in the app")
    args = ap.parse_args()

    out = Path(args.out)
    cropper = HandCropper(margin=args.margin, isolate_bg=False)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera.")

    current, recording, last_save = "A", False, 0.0
    counts = {}

    def count(label):
        if label not in counts:
            d = out / label
            counts[label] = len(list(d.glob("*.jpg"))) if d.exists() else 0
        return counts[label]

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.flip:
            frame = cv2.flip(frame, 1)

        det = cropper.detect(frame)
        vis = frame.copy()
        if det:
            x1, y1, x2, y2 = det["box"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (182, 211, 34), 2)
            if recording and time.time() - last_save >= args.interval:
                folder = out / current
                folder.mkdir(parents=True, exist_ok=True)
                img = cv2.resize(det["crop"], (SIZE, SIZE))
                cv2.imwrite(str(folder / f"{int(time.time() * 1000)}.jpg"), img)
                counts[current] = count(current) + 1
                last_save = time.time()

        vis = cv2.flip(vis, 1)  # mirror for a natural preview (text drawn after, so it reads correctly)
        status = "REC" if recording else "paused"
        color = (60, 60, 255) if recording else (200, 200, 200)
        cv2.putText(vis, f"Letter: {current}   [{status}]   saved: {count(current)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(vis, "a-z letter | 1 space | 2 del | TAB rec on/off | ESC quit", (10, vis.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
        if not det:
            cv2.putText(vis, "no hand detected", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        cv2.imshow("Collect ASL data", vis)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        elif key == 9:
            recording = not recording
        elif key == ord("1"):
            current = "space"
        elif key == ord("2"):
            current = "del"
        elif 0 <= key < 128 and chr(key).isalpha():
            current = chr(key).upper()

    cap.release()
    cv2.destroyAllWindows()
    print("Saved images per class:", {k: v for k, v in sorted(counts.items())})


if __name__ == "__main__":
    main()
