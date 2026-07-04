"""Сборка обучающего набора сегментации: фото + класс-карты (PNG) + групповой сплит.

Источники GT:
  talc     — 42 фото ч1 с экспертными масками талька (src.talc_masks);
             поверх них псевдоразметка сульфидов, тальк имеет приоритет (класс 3).
  ordinary — «Рядовые руды» ч1 (все) + сэмпл ч2/рядовые; классы 0/1/2 псевдоразметкой,
             тальк считаем ≈0 (допущение, задокументировано).
  thin     — «Труднообогатимые» ч1 (все) + сэмпл ч2/тонкие; аналогично.
  Оталькованные ч2 (87) в трейн НЕ идут (тальк есть, но не размечен) — это тест.

Дедуп по md5 с приоритетом talc > thin > ordinary (9 размеченных тальковых кадров
имеют байт-дубли в ч2/рядовые — остаётся экземпляр с GT-маской).
Сплит групповой по specimen (кадры одного шлифа не разъезжаются по train/val).

Запуск: cd solution && python3 -m src.build_trainset
Выход:  artifacts/train_labels/*.png, artifacts/trainset_index.csv
"""
from __future__ import annotations

import hashlib
import os
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src import config as C
from src.pseudo_sulfides import pseudo_label, shares
from src.talc_masks import cluster_dscn, specimen_of

LABEL_DIR = C.ARTIFACTS / "train_labels"
N_SAMPLE_CH2 = 90        # сколько добираем из больших папок ч2
VAL_GROUP_FRAC = 0.18    # доля групп (образцов) в val
CLS_TALC = 3


def _md5(p: str) -> tuple[str, str]:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return p, h.hexdigest()


def _collect() -> list[dict]:
    """Кандидаты (category, path) в порядке приоритета дедупа."""
    talc_df = pd.read_csv(C.ARTIFACTS / "talc_index.csv")
    jobs = [{"category": "talc", "path": r.raw_path, "mask_path": r.mask_path}
            for r in talc_df.itertuples()]

    rng = random.Random(C.SEED)

    def listdir(d: Path) -> list[str]:
        return sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".bmp")))

    for d in (C.PART1 / "Труднообогатимые руды",):
        jobs += [{"category": "thin", "path": str(d / f), "mask_path": ""} for f in listdir(d)]
    f2 = listdir(C.PART2 / "тонкие")
    jobs += [{"category": "thin", "path": str(C.PART2 / "тонкие" / f), "mask_path": ""}
             for f in rng.sample(f2, min(N_SAMPLE_CH2, len(f2)))]

    for d in (C.PART1 / "Рядовые руды",):
        jobs += [{"category": "ordinary", "path": str(d / f), "mask_path": ""} for f in listdir(d)]
    f2 = listdir(C.PART2 / "рядовые")
    jobs += [{"category": "ordinary", "path": str(C.PART2 / "рядовые" / f), "mask_path": ""}
             for f in rng.sample(f2, min(N_SAMPLE_CH2, len(f2)))]
    return jobs


def _build_one(args: tuple[int, dict]) -> dict:
    i, job = args
    rgb = np.asarray(Image.open(job["path"]).convert("RGB"))
    label = pseudo_label(rgb)                        # 0/1/2
    if job["mask_path"]:
        talc = np.asarray(Image.open(job["mask_path"]).convert("L")) > 127
        label[talc] = CLS_TALC                       # экспертный тальк поверх псевдо
    stem = Path(job["path"]).stem
    out = LABEL_DIR / f"{i:04d}_{stem}.png"
    Image.fromarray(label).save(out)
    s = shares(label)
    talc_frac = float((label == CLS_TALC).mean())
    return {**{k: v for k, v in job.items() if k != "mask_path"},
            "label_path": str(out), "width": rgb.shape[1], "height": rgb.shape[0],
            "specimen": specimen_of(Path(job["path"]).name),
            "ordinary_frac": round(s["ordinary_frac"], 4),
            "thin_frac": round(s["thin_frac"], 4), "talc_frac": round(talc_frac, 4)}


def main():
    C.ensure_dirs()
    LABEL_DIR.mkdir(parents=True, exist_ok=True)

    jobs = _collect()
    with Pool(32) as pool:
        hashes = dict(pool.map(_md5, [j["path"] for j in jobs]))
    seen, uniq = set(), []
    for j in jobs:                                    # порядок = приоритет
        h = hashes[j["path"]]
        if h not in seen:
            seen.add(h)
            uniq.append(j)
    print(f"кандидатов {len(jobs)} -> уникальных {len(uniq)} (дедуп md5)")

    with Pool(32) as pool:
        rows = pool.map(_build_one, list(enumerate(uniq)))
    df = pd.DataFrame(rows)

    # общие серии DSCN + групповой стратифицированный сплит
    remap = cluster_dscn(sorted(df.specimen.unique()))
    df["group"] = df.specimen.map(lambda s: remap.get(s, s))
    rng = random.Random(C.SEED)
    df["split"] = "train"
    for cat in df.category.unique():
        cat_groups = sorted(set(df.loc[df.category == cat, "group"]) -
                            set(df.loc[df.split == "val", "group"]))
        rng.shuffle(cat_groups)
        n_val = max(1, round(len(cat_groups) * VAL_GROUP_FRAC))
        val_g = set(cat_groups[:n_val])
        df.loc[df.group.isin(val_g), "split"] = "val"   # группа целиком, во всех категориях

    assert not (set(df.loc[df.split == "train", "group"]) &
                set(df.loc[df.split == "val", "group"])), "утечка групп train/val!"

    df.to_csv(C.ARTIFACTS / "trainset_index.csv", index=False)
    print("\n=== Сводка (фото) ===")
    print(df.groupby(["category", "split"]).size().unstack(fill_value=0).to_string())
    print(f"\nгрупп: train={df.loc[df.split=='train','group'].nunique()} "
          f"val={df.loc[df.split=='val','group'].nunique()}")
    tr = df[df.split == "train"]
    print("средние доли классов в train: ordinary={:.3f} thin={:.3f} talc={:.3f}".format(
        tr.ordinary_frac.mean(), tr.thin_frac.mean(), tr.talc_frac.mean()))
    print(f"index: {C.ARTIFACTS / 'trainset_index.csv'}")


if __name__ == "__main__":
    main()
