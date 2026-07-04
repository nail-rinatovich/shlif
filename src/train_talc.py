"""Отдельная модель талька: бинарный U-Net на ЦЕЛЫХ кадрах (768×768).

Зачем: тальковые области большие и диффузные — тайл 512 полного разрешения не видит
контекста, tile-модель мажет тальк на всю тёмную породу. Здесь кадр целиком (в
даунскейле) + негативные примеры из рядовых/тонких («тёмная порода ≠ тальк»).

Сплит наследуется из trainset_index.csv (group-split по образцам, как у tile-модели).
Метрика выбора чекпоинта: MAE доли талька на кадр (цель ТЗ ±3 п.п.), tiebreak IoU.

Запуск: cd solution && python3 -m src.train_talc --epochs 80
Выход:  checkpoints/talc_best.pt, reports/train_talc/{log.jsonl,metrics.json}
"""
from __future__ import annotations

import argparse
import json
import random

import albumentations as A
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
N_NEG_TRAIN = 80      # негативов (ordinary/thin) в трейн
N_NEG_VAL = 20
TALC_REPEAT = 8       # оверсэмплинг тальковых кадров в эпохе
PASTE_P = 0.5         # с этой вероятностью в train-негатив вклеивается тальк-регион
MIN_REGION_PX = 20000  # регионы мельче не режем в банк синтетики


def tfs(size: int, train: bool) -> A.Compose:
    aug = [A.LongestMaxSize(size),
           A.PadIfNeeded(size, size, border_mode=0, fill=0, fill_mask=0, position="top_left")]
    if train:
        aug += [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5),
                A.Affine(scale=(0.85, 1.2), rotate=(-15, 15), border_mode=0, p=0.4),
                A.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.45, hue=0.04, p=0.8),
                A.RandomGamma(gamma_limit=(70, 140), p=0.4),
                A.ToGray(p=0.10),
                A.GaussNoise(std_range=(0.01, 0.05), p=0.3)]
    aug += [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]
    return A.Compose(aug)


def build_paste_bank(talc_rows: list[dict]) -> list[dict]:
    """Банк вырезанных экспертных тальк-регионов (кадр+маска по bbox) для синтетики.

    Строится ТОЛЬКО из train-кадров — утечки области из val в train нет.
    """
    import cv2
    bank = []
    for r in talc_rows:
        if not r["mask_path"]:
            continue
        mask = (np.asarray(Image.open(r["mask_path"]).convert("L")) > 127).astype(np.uint8)
        img = np.asarray(Image.open(r["path"]).convert("RGB"))
        n, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < MIN_REGION_PX:
                continue
            x, y, w, h = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                          stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
            bank.append({"img": img[y:y + h, x:x + w].copy(),
                         "mask": (cc[y:y + h, x:x + w] == i).astype(np.uint8)})
    return bank


def paste_region(img: np.ndarray, mask: np.ndarray, region: dict,
                 rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """Вклейка тальк-региона в кадр со случайным масштабом/поворотом; маска — точная."""
    import cv2
    rimg, rmask = region["img"], region["mask"]
    k = rng.randint(0, 3)
    if k:
        rimg, rmask = np.rot90(rimg, k).copy(), np.rot90(rmask, k).copy()
    scale = rng.uniform(0.6, 1.3)
    max_side = 0.7 * min(img.shape[0], img.shape[1])
    scale = min(scale, max_side / max(rimg.shape[:2]))
    rh, rw = max(32, int(rimg.shape[0] * scale)), max(32, int(rimg.shape[1] * scale))
    rimg = cv2.resize(rimg, (rw, rh), interpolation=cv2.INTER_AREA)
    rmask = cv2.resize(rmask, (rw, rh), interpolation=cv2.INTER_NEAREST)
    y0 = rng.randint(0, img.shape[0] - rh)
    x0 = rng.randint(0, img.shape[1] - rw)
    out_img, out_mask = img.copy(), mask.copy()
    m = rmask > 0
    out_img[y0:y0 + rh, x0:x0 + rw][m] = rimg[m]
    out_mask[y0:y0 + rh, x0:x0 + rw][m] = 1.0
    return out_img, out_mask


class TalcFrames(Dataset):
    """(кадр, бинарная маска талька, эффективная доля кадра после паддинга)."""

    def __init__(self, rows: list[dict], size: int, train: bool,
                 paste_bank: list[dict] | None = None):
        self.rows = rows
        self.size = size
        self.train = train
        self.bank = paste_bank or []
        self.tf = tfs(size, train)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = np.asarray(Image.open(r["path"]).convert("RGB"))
        if r["mask_path"]:
            mask = (np.asarray(Image.open(r["mask_path"]).convert("L")) > 127).astype(np.float32)
        else:
            mask = np.zeros(img.shape[:2], np.float32)
        # синтетика: в «чистый» кадр вклеиваем настоящий экспертный тальк-регион
        if self.train and self.bank and not r["mask_path"]:
            rng = random.Random(C.SEED * 1_000_003 + i * 97 + (torch.initial_seed() & 0xFFFF))
            if rng.random() < PASTE_P:
                img, mask = paste_region(img, mask, rng.choice(self.bank), rng)
        out = self.tf(image=img, mask=mask)
        h, w = img.shape[:2]
        scale = self.size / max(h, w)
        eff = (round(h * scale), round(w * scale))     # зона кадра без паддинга
        return out["image"], out["mask"].unsqueeze(0), torch.tensor(eff)


def build_rows(final: bool = False) -> tuple[list[dict], list[dict]]:
    talc = pd.read_csv(C.ARTIFACTS / "talc_index.csv")
    idx = pd.read_csv(C.ARTIFACTS / "trainset_index.csv")
    talc_split = idx[idx.category == "talc"][["path", "split"]]
    talc = talc.merge(talc_split, left_on="raw_path", right_on="path", how="left",
                      suffixes=("", "_idx"))
    talc["split"] = talc.split.fillna("train")

    rng = random.Random(C.SEED)
    neg = idx[idx.category.isin(["ordinary", "thin"])]
    neg_tr = neg[neg.split == "train"].sample(N_NEG_TRAIN, random_state=C.SEED)
    neg_va = neg[neg.split == "val"].sample(N_NEG_VAL, random_state=C.SEED)

    def talc_rows(split):
        return [{"path": r.raw_path, "mask_path": r.mask_path}
                for r in talc[talc.split == split].itertuples()]

    def neg_rows(df):
        return [{"path": r.path, "mask_path": ""} for r in df.itertuples()]

    if final:      # продуктовая модель: ВСЕ размеченные кадры в трейн (val лишь для лога)
        tr = (talc_rows("train") + talc_rows("val")) * TALC_REPEAT + neg_rows(neg_tr)
    else:
        tr = talc_rows("train") * TALC_REPEAT + neg_rows(neg_tr)
    va = talc_rows("val") + neg_rows(neg_va)
    rng.shuffle(tr)
    return tr, va


@torch.no_grad()
def evaluate(model, loader, device):
    """MAE доли: раздельно по тальковым кадрам и негативам (FP), + IoU.

    Негативы нельзя смешивать в один MAE — их почти нулевая ошибка маскирует
    реальную ошибку на тальковых (урок первого прогона).
    """
    model.eval()
    inter = union = 0.0
    errs_talc, errs_neg = [], []
    for x, y, eff in loader:
        prob = torch.sigmoid(model(x.to(device))).cpu()
        for k in range(len(prob)):
            h, w = int(eff[k][0]), int(eff[k][1])
            p = prob[k, 0, :h, :w] > 0.5
            g = y[k, 0, :h, :w] > 0.5
            inter += (p & g).sum().item()
            union += (p | g).sum().item()
            err = abs(p.float().mean().item() - g.float().mean().item())
            (errs_talc if g.any() else errs_neg).append(err)
    return (float(np.mean(errs_talc)) * 100 if errs_talc else 0.0,
            float(np.mean(errs_neg)) * 100 if errs_neg else 0.0,
            inter / max(union, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--final", action="store_true",
                    help="продуктовая модель: все 42 кадра в трейн, чекпоинт talc_final.pt "
                         "(последняя эпоха; val-метрики только для лога)")
    args = ap.parse_args()

    random.seed(C.SEED); np.random.seed(C.SEED); torch.manual_seed(C.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = C.REPORTS / "train_talc"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "log.jsonl").write_text("")

    tr_rows, va_rows = build_rows(final=args.final)
    ckpt_name = "talc_final.pt" if args.final else "talc_best.pt"
    bank = build_paste_bank([r for r in tr_rows if r["mask_path"]])
    print(f"[data] train={len(tr_rows)} (talc x{TALC_REPEAT}) val={len(va_rows)} "
          f"final={args.final} paste_bank={len(bank)} регионов")
    tr_ld = DataLoader(TalcFrames(tr_rows, args.size, True, paste_bank=bank),
                       batch_size=args.batch,
                       shuffle=True, num_workers=10, pin_memory=True, drop_last=True,
                       persistent_workers=True)
    va_ld = DataLoader(TalcFrames(va_rows, args.size, False), batch_size=args.batch,
                       shuffle=False, num_workers=6, persistent_workers=True)

    model = smp.Unet(args.encoder, encoder_weights="imagenet",
                     in_channels=3, classes=1).to(device)
    dice = smp.losses.DiceLoss(mode="binary")
    bce = torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    best = (1e9, 0.0)
    for ep in range(1, args.epochs + 1):
        model.train()
        run_loss = 0.0
        for x, y, _ in tr_ld:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device == "cuda"):
                logit = model(x)
                loss = dice(logit, y) + bce(logit, y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            run_loss += loss.item() * x.size(0)
        sch.step()

        mae_talc, fp_neg, iou = evaluate(model, va_ld, device)
        score = mae_talc + 3 * fp_neg           # FP на «чистых» сортах штрафуем жёстко
        rec = {"epoch": ep, "loss": round(run_loss / len(tr_rows), 4),
               "val_mae_talc_pp": round(mae_talc, 2), "val_fp_neg_pp": round(fp_neg, 2),
               "val_iou": round(iou, 4), "score": round(score, 2)}
        with open(run_dir / "log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[ep {ep:02d}] loss={rec['loss']:.3f} MAE_talc={mae_talc:.2f}пп "
              f"FP_neg={fp_neg:.2f}пп IoU={iou:.3f} score={score:.2f}", flush=True)
        if args.final or (score, -iou) < best:   # final: last epoch; иначе best по score
            best = (score, -iou) if not args.final else best
            best_rec = rec
            torch.save({"encoder": args.encoder, "size": args.size,
                        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}},
                       C.CHECKPOINTS / ckpt_name)

    (run_dir / ("metrics_final.json" if args.final else "metrics.json")).write_text(
        json.dumps({"best": best_rec, "encoder": args.encoder, "size": args.size,
                    "epochs": args.epochs, "final": args.final}, indent=2))
    print(f"[done] ({best_rec}) -> checkpoints/{ckpt_name}")


if __name__ == "__main__":
    main()
