"""Обучение U-Net (smp) сегментации 4 классов: фон / обычные / тонкие / тальк.

Данные: artifacts/trainset_index.csv (src.build_trainset) — фото полного разрешения +
класс-карты PNG. Train — случайные кропы 512 (тальковые фото оверсэмплируются),
val — детерминированная сетка тайлов 512 (честный попиксельный подсчёт).
Сильные цветовые аугментации: датасет снят разными камерами (жёлтая ч1 / серая ч2 /
тёмные кадры) — модель закаляем против баланса белого и экспозиции.

Запуск: cd solution && python3 -m src.train_seg --epochs 30
Выход:  checkpoints/seg_best.pt, reports/train_seg/{log.jsonl,metrics.json,val_preview.png}
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src import config as C

Image.MAX_IMAGE_PIXELS = None
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
N_CLASSES = len(C.CLASSES)          # 4
TALC_OVERSAMPLE = 3                 # тальковые фото чаще в эпохе
CROPS_PER_PHOTO = 6


def train_tf(size: int) -> A.Compose:
    return A.Compose([
        A.PadIfNeeded(size, size, border_mode=0, fill=0, fill_mask=0),
        A.RandomCrop(size, size),
        A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5),
        A.Affine(scale=(0.8, 1.25), rotate=(-20, 20), translate_percent=0.05,
                 border_mode=0, p=0.4),
        # --- закалка против домен-шифта камер ---
        A.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.45, hue=0.04, p=0.8),
        A.RandomGamma(gamma_limit=(70, 140), p=0.4),
        A.ToGray(p=0.10),
        A.GaussNoise(std_range=(0.01, 0.06), p=0.3),
        A.ImageCompression(quality_range=(55, 95), p=0.3),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])


def val_tf(size: int) -> A.Compose:
    return A.Compose([
        A.PadIfNeeded(size, size, border_mode=0, fill=0, fill_mask=0,
                      position="top_left"),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])


class TrainCrops(Dataset):
    """Случайные кропы; каждое фото участвует CROPS_PER_PHOTO раз (тальк ×3)."""

    def __init__(self, df: pd.DataFrame, size: int):
        reps = df.apply(
            lambda r: CROPS_PER_PHOTO * (TALC_OVERSAMPLE if r.category == "talc" else 1),
            axis=1)
        self.items = df.loc[df.index.repeat(reps)].reset_index(drop=True)
        self.tf = train_tf(size)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items.iloc[i]
        img = np.asarray(Image.open(r.path).convert("RGB"))
        lab = np.asarray(Image.open(r.label_path))
        out = self.tf(image=img, mask=lab)
        return out["image"], out["mask"].long()


class ValTiles(Dataset):
    """Детерминированная сетка тайлов size×size по всем val-фото."""

    def __init__(self, df: pd.DataFrame, size: int):
        self.df = df.reset_index(drop=True)
        self.size = size
        self.tiles = []
        for idx, r in self.df.iterrows():
            for y in range(0, max(r.height - size, 0) + 1, size):
                for x in range(0, max(r.width - size, 0) + 1, size):
                    self.tiles.append((idx, x, y))
        self.tf = val_tf(size)

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, i):
        idx, x, y = self.tiles[i]
        r = self.df.iloc[idx]
        img = np.asarray(Image.open(r.path).convert("RGB"))[y:y + self.size, x:x + self.size]
        lab = np.asarray(Image.open(r.label_path))[y:y + self.size, x:x + self.size]
        out = self.tf(image=img, mask=lab)
        return out["image"], out["mask"].long()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    conf = torch.zeros(N_CLASSES, N_CLASSES, dtype=torch.long)
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        k = (y.reshape(-1) * N_CLASSES + pred.reshape(-1))
        conf += torch.bincount(k, minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)
    conf = conf.double()
    tp = conf.diag()
    f1 = (2 * tp / (conf.sum(0) + conf.sum(1)).clamp(min=1)).numpy()
    iou = (tp / (conf.sum(0) + conf.sum(1) - tp).clamp(min=1)).numpy()
    return f1, iou, conf.long().numpy()


def save_preview(model, ds: ValTiles, device, out: Path, n=8):
    """[фото | GT | pred] на n информативных val-тайлах (где есть не-фон)."""
    model.eval()
    pal = np.zeros((N_CLASSES, 3), np.uint8)
    for i, name in enumerate(C.CLASSES):
        pal[i] = C.PALETTE.get(name, (0, 0, 0))
    rows, taken = [], 0
    order = list(range(len(ds)))
    random.Random(C.SEED).shuffle(order)
    for i in order:
        x, y = ds[i]
        if (y > 0).float().mean() < 0.05 and taken >= n // 2:
            continue
        with torch.no_grad():
            pred = model(x.unsqueeze(0).to(device)).argmax(1)[0].cpu().numpy()
        img = (x.numpy().transpose(1, 2, 0) * np.array(IMAGENET_STD) +
               np.array(IMAGENET_MEAN))
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        y = y.numpy()

        def colorize(base, cls_map):
            ov = base.copy()
            m = cls_map > 0
            ov[m] = (0.4 * ov[m] + 0.6 * pal[cls_map[m]]).astype(np.uint8)
            return ov

        rows.append(np.concatenate([img, colorize(img, y), colorize(img, pred)], axis=1))
        taken += 1
        if taken >= n:
            break
    Image.fromarray(np.concatenate(rows, axis=0)).save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--run", default="train_seg")
    args = ap.parse_args()

    random.seed(C.SEED); np.random.seed(C.SEED); torch.manual_seed(C.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = C.REPORTS / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "log.jsonl").write_text("")

    df = pd.read_csv(C.ARTIFACTS / "trainset_index.csv")
    tr_df, va_df = df[df.split == "train"], df[df.split == "val"]
    tr_ds = TrainCrops(tr_df, args.size)
    va_ds = ValTiles(va_df, args.size)
    print(f"[data] train photos={len(tr_df)} (samples/epoch={len(tr_ds)}) "
          f"val photos={len(va_df)} (tiles={len(va_ds)})")
    tr_ld = DataLoader(tr_ds, batch_size=args.batch, shuffle=True, num_workers=12,
                       pin_memory=True, drop_last=True, persistent_workers=True)
    va_ld = DataLoader(va_ds, batch_size=args.batch, shuffle=False, num_workers=8,
                       persistent_workers=True)

    model = smp.Unet(args.encoder, encoder_weights="imagenet",
                     in_channels=3, classes=N_CLASSES).to(device)
    # фон дешевле, тальк дороже (редкий и целевой)
    w = torch.tensor([0.4, 1.0, 1.0, 2.0], device=device)
    ce = torch.nn.CrossEntropyLoss(weight=w)
    dice = smp.losses.DiceLoss(mode="multiclass")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    best = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        run_loss = 0.0
        for x, y in tr_ld:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device == "cuda"):
                logit = model(x)
                loss = ce(logit, y) + dice(logit, y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            run_loss += loss.item() * x.size(0)
        sch.step()

        f1, iou, conf = evaluate(model, va_ld, device)
        target = float(np.mean(f1[1:]))            # mean F1 по ordinary/thin/talc
        rec = {"epoch": ep, "loss": round(run_loss / len(tr_ds), 4),
               "f1": [round(float(v), 4) for v in f1],
               "iou": [round(float(v), 4) for v in iou],
               "mean_f1_fg": round(target, 4)}
        with open(run_dir / "log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[ep {ep:02d}] loss={rec['loss']:.3f} "
              f"F1 bg/ord/thin/talc={'/'.join(f'{v:.3f}' for v in f1)} "
              f"meanFG={target:.4f}", flush=True)
        if target > best:
            best = target
            torch.save({"encoder": args.encoder, "classes": C.CLASSES,
                        "size": args.size,
                        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}},
                       C.CHECKPOINTS / "seg_best.pt")
            save_preview(model, va_ds, device, run_dir / "val_preview.png")
            np.savetxt(run_dir / "confusion.txt", conf, fmt="%d")

    (run_dir / "metrics.json").write_text(json.dumps(
        {"best_mean_f1_fg": round(best, 4), "encoder": args.encoder,
         "epochs": args.epochs, "size": args.size}, indent=2))
    print(f"[done] best mean F1(fg)={best:.4f} -> checkpoints/seg_best.pt")


if __name__ == "__main__":
    main()
