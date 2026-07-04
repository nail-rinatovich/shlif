"""Веб-сервис «Скажи мне, кто твой шлиф» — анализ руд по ОМ-снимкам.

FastAPI + одна HTML-страница в стиле Windows (см. web/index.html).
Вердикт выдаёт ЭКСПЕРТНОЕ ПРАВИЛО по долям фаз из сегментации (не классификатор).

Запуск:  cd solution && uvicorn app:app --host 0.0.0.0 --port 8000
Модель:  checkpoints/seg_best.pt (обучается src/train_seg.py)
"""
from __future__ import annotations

import base64
import io
import json
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

from src import config as C
from src.infer import (apply_rule, compute_class_map, load_model, load_talc_model,
                       make_overlay, make_zone_map, phase_shares)

Image.MAX_IMAGE_PIXELS = None
WEB_DIR = Path(__file__).parent / "web"

app = FastAPI(title="Скажи мне, кто твой шлиф")
_state: dict = {"model": None, "device": None, "talc": None}


def _model():
    if _state["model"] is None:
        _state["model"], _state["device"] = load_model()
        _state["talc"] = load_talc_model(_state["device"])
    return _state["model"], _state["talc"], _state["device"]


def _b64(im: Image.Image, fmt="JPEG", quality=88) -> str:
    buf = io.BytesIO()
    im.save(buf, format=fmt, quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/help")
def help_page():
    return FileResponse(WEB_DIR / "help.html")


@app.post("/api/report_pdf")
async def report_pdf(payload: dict):
    """Серверная генерация PDF-отчёта (браузерная печать вела себя по-разному —
    файл, собранный на сервере, одинаков у всех)."""
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    d = payload
    sh = d.get("shares", {})
    pct = lambda v: f"{100 * float(v):.1f}%"

    # шрифты с кириллицей: сперва свои (в Docker-образе системных нет), потом системные
    font_dir = Path(__file__).parent / "assets" / "fonts"
    if not (font_dir / "DejaVuSans.ttf").exists():
        font_dir = Path("/usr/share/fonts/truetype/dejavu")

    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=14)
    pdf.add_page()
    pdf.add_font("DejaVu", "", str(font_dir / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(font_dir / "DejaVuSans-Bold.ttf"))

    pdf.set_font("DejaVu", "B", 15)
    pdf.cell(0, 9, "Скажи мне, кто твой шлиф — отчёт", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("DejaVu", "", 10)
    pdf.cell(0, 6, f"Файл: {d.get('filename','—')} ({d.get('width','?')}×{d.get('height','?')} px)"
                   f"  ·  дата: {datetime.now().strftime('%d.%m.%Y %H:%M')}"
                   f"  ·  обработка: {d.get('seconds','?')} с",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2)
    pdf.set_font("DejaVu", "B", 12)
    pdf.cell(0, 7, f"Вердикт: {str(d.get('verdict','—')).upper()}",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("DejaVu", "", 10)
    pdf.multi_cell(0, 5.5, f"Сработавшее правило: {d.get('rule','—')}",
                   new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2)

    col1, col2, col3, rh = 78, 42, 42, 7
    pdf.set_font("DejaVu", "B", 10)
    for txt, w in (("фаза", col1), ("% площади", col2), ("% сульфидов", col3)):
        pdf.cell(w, rh, txt, border=1)
    pdf.ln(rh)
    pdf.set_font("DejaVu", "", 10)
    rows = [
        ("сульфиды, всего", pct(sh.get("sulfide_frac", 0)), "100%"),
        ("— обычные срастания", pct(sh.get("ordinary_frac", 0)),
         pct(sh.get("ordinary_share_of_sulfides", 0))),
        ("— тонкие срастания", pct(sh.get("thin_frac", 0)),
         pct(sh.get("thin_share_of_sulfides", 0))),
        ("тальк", pct(sh.get("talc_frac", 0)), "—"),
    ]
    for a, b, c in rows:
        pdf.cell(col1, rh, a, border=1)
        pdf.cell(col2, rh, b, border=1)
        pdf.cell(col3, rh, c, border=1)
        pdf.ln(rh)
    pdf.ln(2)

    pdf.multi_cell(0, 5.5, "Заключение: " + str(d.get("conclusion", "—")).replace("⚠", "[!]"),
                   new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("DejaVu", "", 8.5)
    pdf.set_text_color(90, 90, 90)
    pdf.multi_cell(0, 4.5, str(d.get("disclaimer", "")),
                   new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(0, 0, 0)

    if d.get("overlay_b64"):
        try:
            img = io.BytesIO(base64.b64decode(d["overlay_b64"]))
            pdf.ln(3)
            pdf.image(img, w=pdf.epw)          # на всю ширину печатной области
        except Exception:
            pass

    out = bytes(pdf.output())
    from fastapi.responses import Response
    safe = re.sub(r"[^\w.\-]", "_", str(d.get("filename", "report")))[:60]
    return Response(out, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{safe}.report.pdf"'})


@app.post("/api/correction")
async def correction(payload: dict):
    """Режим экспертной проверки (active learning): геолог прислал исправление маски.

    Сохраняем PNG-слой правок (чистые цвета палитры = классы) + мету — это набор
    для дообучения; см. reports/corrections/.
    """
    fn = str(payload.get("filename", "unknown"))[:80]
    safe = re.sub(r"[^\w.\-]", "_", fn)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = C.REPORTS / "corrections"
    out.mkdir(parents=True, exist_ok=True)
    try:
        data = base64.b64decode(payload["mask_png_b64"].split(",")[-1])
    except Exception:
        return JSONResponse({"error": "mask_png_b64 отсутствует или битый"}, 400)
    (out / f"{ts}_{safe}.png").write_bytes(data)
    meta = {k: payload.get(k) for k in ("filename", "verdict", "note", "width", "height")}
    meta.update(timestamp=ts,
                palette={"ordinary": [0, 200, 0], "thin": [230, 40, 40],
                         "talc": [40, 90, 255]})
    (out / f"{ts}_{safe}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return {"status": "saved", "file": f"{ts}_{safe}.png",
            "message": "Исправление сохранено в набор дообучения. Спасибо, эксперт!"}


@app.get("/api/health")
def health():
    import torch
    ckpt = (C.CHECKPOINTS / "seg_best.pt").exists()
    return {"status": "ok", "model_ready": ckpt,
            "device": "cuda" if torch.cuda.is_available() else "cpu"}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    if not (C.CHECKPOINTS / "seg_best.pt").exists():
        return JSONResponse({"error": "Модель ещё обучается — чекпоинт не найден."}, 503)
    t0 = time.time()
    raw = await file.read()
    img = Image.open(io.BytesIO(raw))
    w0, h0 = img.size
    # полное разрешение даже для панорам: draft глушит тальк и мельчит зёрна (см. infer)
    rgb = np.asarray(img.convert("RGB"))

    model, talc_model, device = _model()
    cls_map = compute_class_map(model, talc_model, device, rgb)
    # файл экспертной разметки (синие контуры)? считаем тальк по контурам эксперта
    expert = None
    if rgb.size < 3 * 40e6:
        from src.talc_masks import detect_expert_annotation
        expert = detect_expert_annotation(rgb)
    if expert is not None:
        cls_map[cls_map == 3] = 0
        cls_map[expert > 0] = 3
    sh = phase_shares(cls_map)
    rule = apply_rule(sh)

    preview = Image.fromarray(rgb)
    preview.thumbnail((1600, 1600))
    overlay = make_overlay(rgb, cls_map, max_side=1600)
    zones, zone_counts = make_zone_map(rgb, cls_map)

    talc_pct = 100 * sh["talc_frac"]
    thin_share = 100 * sh["thin_share_of_sulfides"]
    conclusion = (
        f"Руда классифицирована как {rule['verdict']} ({rule['rule']}). "
        f"Доля сульфидов ≈ {100*sh['sulfide_frac']:.1f}% площади: обычные срастания "
        f"{100*sh['ordinary_frac']:.1f}% ({100-thin_share:.0f}% сульфидной массы), тонкие "
        f"{100*sh['thin_frac']:.1f}% ({thin_share:.0f}%). Содержание талька ≈ {talc_pct:.1f}% "
        f"площади (порог правила — {100*C.TALC_THRESHOLD:.0f}%).")
    if expert is not None:
        conclusion = ("⚠ На снимке обнаружена экспертная разметка (синие контуры) — "
                      "это файл из «Области оталькования». Доля талька рассчитана "
                      "ПО КОНТУРАМ ЭКСПЕРТА (заливка областей), а не моделью. "
                      "Для оценки модели загрузите чистый оригинал снимка. ") + conclusion

    result = {
        "filename": file.filename, "width": w0, "height": h0,
        "seconds": round(time.time() - t0, 1), "annotated_input": expert is not None,
        "verdict": rule["verdict"], "rule": rule["rule"], "conclusion": conclusion,
        "shares": {k: round(v, 5) for k, v in sh.items()},
        "threshold": C.TALC_THRESHOLD,
        "zone_counts": zone_counts,
        "image_b64": _b64(preview), "overlay_b64": _b64(overlay),
        "zones_b64": _b64(zones),
        "disclaimer": ("Разметка срастаний в обучающих данных отсутствовала — модель "
                       "обучена на авторазметке по проверяемым правилам (яркость + "
                       "морфология) и 42 экспертных контурах талька."),
    }
    # серверный лог анализов (jsonl); ошибки записи не должны ронять ответ
    try:
        entry = {"timestamp": datetime.now().isoformat(), "filename": result["filename"],
                 "width": w0, "height": h0, "seconds": result["seconds"],
                 "verdict": result["verdict"], "annotated_input": result["annotated_input"],
                 "shares": result["shares"]}
        with (C.REPORTS / "service_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass
    return result
