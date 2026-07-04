"""Псевдоразметка сульфидов: сегментация светлой фазы + типизация срастаний.

GT для срастаний в датасете нет (проверено попиксельно), поэтому строим разметку
интерпретируемыми правилами — их геолог может проверить и оспорить:

  1) Сульфиды = светлая фаза. Яркость нормируется перцентилями кадра (устойчивость
     к разной экспозиции), порог = max(Otsu, HARD_FLOOR) — защита от кадров почти
     без сульфидов, где Otsu режет породу пополам.
  2) Тип срастания — по морфологии каждой связной компоненты:
       thin (тонкое):   узкие прожилки/перья/сетка — малая характерная толщина
                        (медиана distance transform) ИЛИ низкая компактность (solidity);
       ordinary (обычное): крупное компактное зерно.
     Пороги толщины нормированы на ширину кадра (масштабы съёмки разные: 5x/10x/20x).
  3) Совсем мелкая пыль (< MIN_AREA_FRAC площади кадра) — в фон.

Запуск: cd solution && python3 -m src.pseudo_sulfides
Выход:  reports/sulfide_gallery/sheet_*.png — QC-галерея,
        reports/sulfide_calibration.csv — агрегаты по папкам сортов
        (санити: на «рядовых» должно преобладать ordinary, на «тонких» — thin).
"""
from __future__ import annotations

import os
import random
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src import config as C

GALLERY_DIR = C.REPORTS / "sulfide_gallery"

# --- параметры сегментации сульфидов ---
P_LO, P_HI = 1.0, 99.7        # перцентили нормировки яркости
HARD_FLOOR = 140              # минимальный порог (0..255 после нормировки)
OPEN_KERNEL = 3               # лёгкое открытие против jpeg-шума

# --- параметры типизации компонент (доли ширины кадра) ---
MIN_AREA_FRAC = 6e-6          # мельче — фон (пыль/шум); 2272px -> ~31 px
THIN_HALF_W = 0.0030          # характерная ПОЛУтолщина: медиана dist < 0.3% ширины -> thin
SOLIDITY_THIN = 0.35          # рыхлая/сетчатая форма -> thin
BIG_AREA_FRAC = 0.002         # особо крупные компактные зёрна всегда ordinary

CLS_ORD, CLS_THIN = 1, 2      # индексы классов (как в config.CLASSES)


def sulfide_mask(rgb: np.ndarray) -> np.ndarray:
    """Бинарная маска светлой (сульфидной) фазы, устойчивая к экспозиции."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lo, hi = np.percentile(g, (P_LO, P_HI))
    gn = np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
    g8 = (gn * 255).astype(np.uint8)
    otsu_thr, _ = cv2.threshold(g8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(float(otsu_thr), HARD_FLOOR)
    mask = (g8 > thr).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KERNEL, OPEN_KERNEL))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)


def classify_intergrowths(mask: np.ndarray) -> np.ndarray:
    """Класс-карта: 0 фон, 1 обычные срастания, 2 тонкие — по морфологии компонент."""
    h, w = mask.shape
    min_area = MIN_AREA_FRAC * h * w
    thin_half = THIN_HALF_W * w
    big_area = BIG_AREA_FRAC * h * w

    out = np.zeros((h, w), np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue                                   # пыль -> фон
        comp = cc == i
        d = dist[comp]
        med_half = float(np.median(d[d > 0])) if (d > 0).any() else 0.0
        x, y, cw, ch = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                        stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
        sub = comp[y:y + ch, x:x + cw].astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull_area = sum(cv2.contourArea(cv2.convexHull(c)) for c in cnts) or 1.0
        solidity = area / hull_area

        if area >= big_area and solidity > 0.6 and med_half > thin_half:
            cls = CLS_ORD                              # крупное компактное зерно
        elif med_half < thin_half or solidity < SOLIDITY_THIN:
            cls = CLS_THIN                             # прожилки/перья/сетка
        else:
            cls = CLS_ORD
        out[comp] = cls
    return out


def pseudo_label(rgb: np.ndarray) -> np.ndarray:
    """Полная псевдо-класс-карта сульфидов (0/1/2) для кадра."""
    return classify_intergrowths(sulfide_mask(rgb))


def shares(cls_map: np.ndarray) -> dict:
    """Доли площадей по классам (от всего кадра) и thin-доля от сульфидов."""
    n = cls_map.size
    ord_f = float((cls_map == CLS_ORD).sum()) / n
    thin_f = float((cls_map == CLS_THIN).sum()) / n
    sulf = ord_f + thin_f
    return {"ordinary_frac": ord_f, "thin_frac": thin_f, "sulfide_frac": sulf,
            "thin_share": thin_f / sulf if sulf > 0 else 0.0}


# ---------------------------------------------------------------- QC

SAMPLE_DIRS = [
    ("ryad_ch1", C.PART1 / "Рядовые руды"),
    ("trudn_ch1", C.PART1 / "Труднообогатимые руды"),
    ("tonkie_ch2", C.PART2 / "тонкие"),
    ("ryad_ch2", C.PART2 / "рядовые"),
]


def _font():
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except OSError:
        return ImageFont.load_default()


def _overlay_classes(rgb: np.ndarray, cls_map: np.ndarray) -> np.ndarray:
    ov = rgb.copy()
    for cls, name in ((CLS_ORD, "ordinary"), (CLS_THIN, "thin")):
        m = cls_map == cls
        ov[m] = (0.45 * ov[m] + 0.55 * np.array(C.PALETTE[name])).astype(np.uint8)
    return ov


def _qc_one(args) -> tuple:
    tag, path = args
    rgb = np.asarray(Image.open(path).convert("RGB"))
    cls_map = pseudo_label(rgb)
    s = shares(cls_map)
    row_h = 260
    def th(a):
        im = Image.fromarray(a)
        im.thumbnail((10_000, row_h))
        return np.asarray(im)
    panel = np.concatenate([th(rgb), th(_overlay_classes(rgb, cls_map))], axis=1)
    return tag, Path(path).name, s, panel


def _agg_one(args) -> dict:
    tag, path = args
    rgb = np.asarray(Image.open(path).convert("RGB"))
    return {"folder": tag, "filename": Path(path).name, **shares(pseudo_label(rgb))}


def main(n_gallery: int = 3, n_agg: int = 30, seed: int = C.SEED):
    C.ensure_dirs()
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    gallery_jobs, agg_jobs = [], []
    for tag, d in SAMPLE_DIRS:
        files = sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg")))
        pick = rng.sample(files, min(len(files), max(n_gallery, n_agg)))
        gallery_jobs += [(tag, str(d / f)) for f in pick[:n_gallery]]
        agg_jobs += [(tag, str(d / f)) for f in pick[:n_agg]]

    with Pool(min(32, os.cpu_count() or 4)) as pool:
        panels = pool.map(_qc_one, gallery_jobs)
        aggs = pool.map(_agg_one, agg_jobs)

    # галерея: 6 строк на лист
    font = _font()
    per = 6
    for p in range(0, len(panels), per):
        chunk = panels[p:p + per]
        w = max(r[3].shape[1] for r in chunk)
        parts = []
        for tag, name, s, img in chunk:
            cap = Image.new("RGB", (w, 36), (255, 255, 255))
            d = ImageDraw.Draw(cap)
            d.text((10, 7), f"[{tag}] {name}  |  sulfide {100*s['sulfide_frac']:.1f}%  "
                            f"ordinary {100*s['ordinary_frac']:.1f}%  thin {100*s['thin_frac']:.1f}%  "
                            f"thin-share {100*s['thin_share']:.0f}%", fill=(0, 0, 0), font=font)
            if img.shape[1] < w:
                img = np.pad(img, ((0, 0), (0, w - img.shape[1]), (0, 0)), constant_values=245)
            parts += [np.asarray(cap), img]
        Image.fromarray(np.concatenate(parts, axis=0)).save(GALLERY_DIR / f"sheet_{p // per + 1}.png")

    df = pd.DataFrame(aggs)
    df.to_csv(C.REPORTS / "sulfide_calibration.csv", index=False)
    print("=== Калибровка по папкам (санити: thin-share тонкие > рядовые) ===")
    print(df.groupby("folder")[["sulfide_frac", "ordinary_frac", "thin_frac", "thin_share"]]
          .median().round(3).to_string())
    print(f"\nгалерея: {GALLERY_DIR}/sheet_*.png  | листов: {(len(panels)+per-1)//per}")


if __name__ == "__main__":
    main()
