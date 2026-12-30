"""力度字形值分类器(小型 CNN):字形图像 → 力度值(11 类),绕开字母组装。

输入 64×64 灰度,~1200 样本,几分钟收敛。输出 data/runs/dyn_cls/best.pt(torch)。
用法:
    python scripts/train_dyn_classifier.py --data data/dyn_cls --out data/runs/dyn_cls
"""
import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from omr.io import imread_gray  # noqa: E402


class DynClassifier(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        x = self.features(x).flatten(1)
        return self.fc(x)


class GlyphDataset(Dataset):
    def __init__(self, root, labels_csv, class_names, size=64):
        self.root = Path(root)
        self.size = size
        self.cls = class_names
        self.items = []
        for row in csv.reader(open(labels_csv, encoding="utf-8")):
            if len(row) == 2 and row[1] in self.cls:
                self.items.append((row[0], self.cls.index(row[1])))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, label = self.items[i]
        img = imread_gray(self.root / "crops" / name)
        if img is None:
            img = np.zeros((self.size, self.size), np.uint8)
        h, w = img.shape
        s = self.size
        img = cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)
        x = img.astype(np.float32) / 255.0
        return torch.tensor(x).unsqueeze(0), label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dyn_cls")
    ap.add_argument("--out", default="data/runs/dyn_cls")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    data = Path(args.data)
    labels_csv = data / "labels.csv"
    classes = sorted({r[1] for r in csv.reader(open(labels_csv, encoding="utf-8"))})
    print(f"类别: {classes}")

    ds = GlyphDataset(data, labels_csv, classes)
    n = len(ds)
    n_train = int(n * 0.8)
    train_ds, val_ds = torch.utils.data.random_split(
        ds, [n_train, n - n_train],
        generator=torch.Generator().manual_seed(0))
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DynClassifier(len(classes)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best = 0.0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                correct += (model(x).argmax(1) == y).sum().item()
                total += y.size(0)
        acc = correct / total
        if acc > best:
            best = acc
            torch.save({"state_dict": model.state_dict(), "classes": classes},
                       out / "best.pt")
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch}: val_acc {acc:.3f}", flush=True)
    print(f"最佳 val_acc {best:.3f} | 模型 {out / 'best.pt'}")


if __name__ == "__main__":
    main()
