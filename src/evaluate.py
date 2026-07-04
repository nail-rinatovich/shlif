"""Оценка модели на отложенных (val) фото — полнокадрово, как в бою.

Метрики:
  1) Тальк: |Δ доли| в процентных пунктах на кадр (vs экспертная разметка, 42-кадровый
     сет) + попиксельные IoU/F1. Цель ТЗ: ≤ ±3 п.п.
  2) Срастания (ordinary/thin): попиксельный F1 vs псевдо-GT (наша разметка правилами).
     Цель ТЗ: ≥ 0.90 — трактуем относительно нашей же разметки, это честно указываем.
  3) End-to-end сорт: вердикт правила vs метка папки (3 сорта). Учитываем шум меток.
  + два худших кадра по каждому направлению — в галерею разбора ошибок.

Запуск: cd solution && python3 -m src.evaluate
Выход:  reports/evaluation/{report.md, per_image.csv, errors_*.png}
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src import config as C
from src.infer import (apply_rule, compute_class_map, load_model, load_talc_model,
                       make_overlay, phase_shares)

OUT_DIR = C.REPORTS / "evaluation"
CAT2GRADE = {"ordinary": "рядовая", "thin": "труднообогатимая", "talc": "оталькованная"}
N = len(C.CLASSES)


def confusion(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    k = gt.astype(np.int64) * N + pred.astype(np.int64)
    return np.bincount(k.reshape(-1), minlength=N * N).reshape(N, N)


def f1_iou_from_conf(conf: np.ndarray):
    tp = np.diag(conf).astype(float)
    f1 = 2 * tp / np.maximum(conf.sum(0) + conf.sum(1), 1)
    iou = tp / np.maximum(conf.sum(0) + conf.sum(1) - tp, 1)
    return f1, iou


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(C.ARTIFACTS / "trainset_index.csv")
    va = df[df.split == "val"].reset_index(drop=True)
    model, device = load_model()
    talc_model = load_talc_model(device, prefer_final=False)   # честная held-out оценка
    print(f"[eval] val photos={len(va)} on {device} "
          f"(talc model: {'on' if talc_model else 'off'})")

    rows, confs = [], np.zeros((N, N), np.int64)
    per_talc_conf = np.zeros((N, N), np.int64)
    for _, r in va.iterrows():
        rgb = np.asarray(Image.open(r.path).convert("RGB"))
        gt = np.asarray(Image.open(r.label_path))
        pred = compute_class_map(model, talc_model, device, rgb)
        conf = confusion(gt, pred)
        confs += conf
        if r.category == "talc":
            per_talc_conf += conf
        sh = phase_shares(pred)
        rule = apply_rule(sh)
        gt_sh = phase_shares(gt)
        rows.append({
            "filename": r.path.split("/")[-1], "category": r.category, "group": r.group,
            "pred_talc": sh["talc_frac"], "gt_talc": gt_sh["talc_frac"],
            "talc_err_pp": 100 * (sh["talc_frac"] - gt_sh["talc_frac"]),
            "pred_ord": sh["ordinary_frac"], "pred_thin": sh["thin_frac"],
            "gt_ord": gt_sh["ordinary_frac"], "gt_thin": gt_sh["thin_frac"],
            "verdict": rule["verdict"], "expected": CAT2GRADE[r.category],
            "verdict_ok": rule["verdict"] == CAT2GRADE[r.category],
        })
        print(f"  {rows[-1]['filename']:28s} [{r.category:8s}] -> {rule['verdict']:16s} "
              f"talc {100*sh['talc_frac']:5.1f}% (gt {100*gt_sh['talc_frac']:5.1f}%)", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "per_image.csv", index=False)

    f1_all, iou_all = f1_iou_from_conf(confs)
    talc_rows = res[res.category == "talc"]
    talc_mae = talc_rows.talc_err_pp.abs().mean() if len(talc_rows) else float("nan")
    talc_within3 = (talc_rows.talc_err_pp.abs() <= 3).mean() if len(talc_rows) else float("nan")
    acc = res.verdict_ok.mean()

    # --- markdown-отчёт ---
    lines = ["# Оценка на отложенных фото (val, group-split по образцам)", ""]
    lines += [f"- Фото в val: **{len(res)}** (talc {len(talc_rows)}, "
              f"ordinary {(res.category=='ordinary').sum()}, thin {(res.category=='thin').sum()})", ""]
    lines += ["## 1. Попиксельная сегментация (весь val)",
              "", "| класс | F1 | IoU |", "|---|---|---|"]
    for i, name in enumerate(C.CLASSES):
        lines.append(f"| {name} | {f1_all[i]:.3f} | {iou_all[i]:.3f} |")
    f1t, iout = f1_iou_from_conf(per_talc_conf)
    lines += ["", f"Тальк на 42-кадровом сете (экспертная разметка): "
              f"F1={f1t[3]:.3f}, IoU={iout[3]:.3f}", ""]
    lines += ["## 2. Доля талька (цель ТЗ: ±3 п.п.)", "",
              f"- MAE = **{talc_mae:.2f} п.п.**; в пределах ±3 п.п.: "
              f"**{100*talc_within3:.0f}%** кадров", ""]
    lines += ["## 3. End-to-end сорт по правилу (vs метка папки)", "",
              f"- Точность: **{100*acc:.1f}%** ({res.verdict_ok.sum()}/{len(res)})", "",
              "Матрица (папка → вердикт):", "```",
              pd.crosstab(res.expected, res.verdict).to_string(), "```", "",
              "_Метки папок шумные (≈25 межклассовых дублей в датасете) — часть_",
              "_расхождений это ошибки меток, разбор в презентации._", ""]

    # --- галерея ошибок: худшие по |talc err| и по вердикту ---
    def _save_err(row, tag):
        src_path = va.loc[va.path.str.endswith(row.filename), "path"].iloc[0]
        rgb = np.asarray(Image.open(src_path).convert("RGB"))
        pred = compute_class_map(model, talc_model, device, rgb)
        make_overlay(rgb, pred, max_side=1600).save(OUT_DIR / f"errors_{tag}_{row.filename}.jpg",
                                                    quality=88)

    worst_talc = talc_rows.reindex(talc_rows.talc_err_pp.abs().sort_values(ascending=False).index)
    for _, w in worst_talc.head(2).iterrows():
        _save_err(w, "talc")
        lines.append(f"- Ошибка талька {w.talc_err_pp:+.1f} п.п.: `{w.filename}` "
                     f"(pred {100*w.pred_talc:.1f}% vs gt {100*w.gt_talc:.1f}%)")
    bad_verdict = res[~res.verdict_ok]
    for _, w in bad_verdict.head(2).iterrows():
        _save_err(w, "verdict")
        lines.append(f"- Ошибка сорта: `{w.filename}` папка={w.expected} → вердикт={w.verdict}")

    (OUT_DIR / "report.md").write_text("\n".join(lines))
    print("\n".join(lines[:30]))
    print(f"\n[report] {OUT_DIR}/report.md")


if __name__ == "__main__":
    main()
