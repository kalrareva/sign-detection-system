"""Fine-tune your trained model on your own webcam images (plus some Kaggle data).

Example:
  python finetune.py --base-model best_asl_mobilenet.pth --custom-dir data/custom \
      --kaggle-dir /path/to/asl_alphabet_train/asl_alphabet_train --out models/asl_mobilenet_ft.pth

Then run the app with:  python app.py --model models/asl_mobilenet_ft.pth
Better still: record a second session in a different place and pass it as --val-dir,
so the validation score reflects how it behaves on genuinely new conditions.
"""
import argparse
import random
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

EXTS = {".jpg", ".jpeg", ".png"}


def scan(root, class_to_idx):
    items = []
    for cls_dir in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        if cls_dir.name not in class_to_idx:
            print(f"  skipping unknown folder: {cls_dir.name}")
            continue
        for f in cls_dir.iterdir():
            if f.suffix.lower() in EXTS:
                items.append((str(f), class_to_idx[cls_dir.name]))
    return items


class ImgDS(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return self.tf(Image.open(path).convert("RGB")), label


def run_epoch(model, loader, device, criterion, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total = correct = 0
    loss_sum = 0.0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
    return loss_sum / max(total, 1), correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="best_asl_mobilenet.pth")
    ap.add_argument("--custom-dir", default="data/custom")
    ap.add_argument("--kaggle-dir", default=None, help="optional: original Kaggle train folder")
    ap.add_argument("--kaggle-fraction", type=float, default=0.1)
    ap.add_argument("--custom-repeat", type=int, default=3, help="how many times to repeat your own images per epoch")
    ap.add_argument("--val-dir", default=None, help="optional separate folder for validation")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="models/asl_mobilenet_ft.pth")
    args = ap.parse_args()

    random.seed(0)
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.base_model, map_location="cpu", weights_only=False)
    classes = ckpt["classes"]
    size = ckpt.get("img_size", 224)
    mean = ckpt.get("mean", [0.485, 0.456, 0.406])
    std = ckpt.get("std", [0.229, 0.224, 0.225])
    state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict"))
    class_to_idx = {c: i for i, c in enumerate(classes)}

    if "classifier.3.weight" in state_dict or "mobilenet" in str(args.base_model).lower():
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
    else:
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(state_dict)
    model.to(device)

    print("Scanning custom images…")
    custom = scan(args.custom_dir, class_to_idx)
    if not custom:
        raise SystemExit("No custom images found. Run collect_data.py first.")

    if args.val_dir:
        val_items = scan(args.val_dir, class_to_idx)
    else:
        random.shuffle(custom)
        n_val = max(1, int(0.15 * len(custom)))
        val_items, custom = custom[:n_val], custom[n_val:]
        print("No --val-dir given: using a random 15% of your images for validation.\n"
              "  (Consecutive frames look alike, so this score is optimistic.)")

    train_items = custom * args.custom_repeat
    if args.kaggle_dir:
        kaggle = scan(args.kaggle_dir, class_to_idx)
        random.shuffle(kaggle)
        train_items += kaggle[: int(len(kaggle) * args.kaggle_fraction)]
    print(f"train images/epoch: {len(train_items)} | val images: {len(val_items)}")

    train_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(mean, std),
    ])

    train_loader = DataLoader(ImgDS(train_items, train_tf), batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(ImgDS(val_items, val_tf), batch_size=args.batch, num_workers=0)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    _, base_acc = run_epoch(model, val_loader, device, criterion)
    print(f"Validation accuracy BEFORE fine-tuning: {base_acc:.3f}")

    best = -1.0
    for ep in range(1, args.epochs + 1):
        tl, ta = run_epoch(model, train_loader, device, criterion, optimizer)
        vl, va = run_epoch(model, val_loader, device, criterion)
        print(f"epoch {ep:2d} | train loss {tl:.3f} acc {ta:.3f} | val loss {vl:.3f} acc {va:.3f}")
        if va >= best:
            best = va
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "classes": classes,
                        "img_size": size, "mean": mean, "std": std}, args.out)
    print(f"Best val accuracy {best:.3f} -> saved to {args.out}")


if __name__ == "__main__":
    main()
