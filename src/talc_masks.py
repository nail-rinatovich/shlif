"""GT-маски талька из синей экспертной разметки («Области оталькования»).

42 пары «чистое фото ↔ копия с синими контурами» (имена совпадают, пиксели совмещены).
Линии — фломастер RGB≈(6,7,233), толщина ~12 px. Контуры обводят ОБЛАСТИ оталькования;
часть контуров разорвана или упирается в край кадра.

Два метода заливки (сравниваются в QC-галерее):
  closed    — заливаются только явно замкнутые петли (консервативный; теряет области,
              обрезанные краем кадра);
  edgeaware — край кадра считается границей области: «тальк» = всё, что не достижимо
              floodfill'ом от свободных углов кадра (ловит области у края; может
              переоценить, если контуры дырявые и режут кадр на камеры).

Выбор per-file: edgeaware, если его доля ≤ MAX_EDGE_FRAC, иначе closed; поверх —
ручные OVERRIDES по итогам визуального QC.

Запуск:  cd solution && python3 -m src.talc_masks
Выход:   artifacts/talc_masks/*.png, artifacts/talc_index.csv,
         reports/talc_gallery/sheet_*.png (сортировка по расхождению методов)
"""
from __future__ import annotations

import os
import re
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src import config as C

# pandas импортируется лениво в build() — рантайм-инференсу (deploy) он не нужен

MASK_DIR = C.ARTIFACTS / "talc_masks"
GALLERY_DIR = C.REPORTS / "talc_gallery"

MAX_EDGE_FRAC = 0.50     # защита: edgeaware > 50% кадра — не верим, откат на closed
MIN_COMPONENT = 2000     # px; мельче — мусор/огрызки линий
ROW_H = 250              # высота строки галереи

# Ручные решения по итогам визуального QC: имя файла ->
#   "closed" | "edgeaware" | "edgeaware_dark" | "edge_frame61"
# 2550375-1: контуры+края отрезают от углов светлый сульфидный массив; edgeaware даёт 71%
# (захват сульфидов), closed теряет нижнюю зону. Тёмный фильтр камер решает оба дефекта.
# edge_frame61: обведённая область сливается с фоном через большой разрыв контура —
# агрессивное замыкание (ядро 61px) отделяет её (проверено глазами: список ниже).
OVERRIDES: dict[str, str] = {
    "2550375-1 10х.JPG": "edgeaware_dark",   # светлый сульфидный массив отрезан от углов
    "DSCN3042.JPG": "edge_frame61",          # сторона контура спорная, решала фотометрия
}


# ---------------------------------------------------------------- построение масок

def blue_line_mask(rgb: np.ndarray) -> np.ndarray:
    """Пиксели синего фломастера (включая голубоватый jpeg-ореол)."""
    a = rgb.astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return ((b > 90) & (b - r > 40) & (b - g > 25)).astype(np.uint8)


def _close(line: np.ndarray, k: int = 9, iters: int = 2) -> np.ndarray:
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx((line * 255).astype(np.uint8), cv2.MORPH_CLOSE, ker, iterations=iters)


def _drop_small(mask: np.ndarray, min_area: int = MIN_COMPONENT) -> np.ndarray:
    n, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            mask[cc == i] = 0
    return mask


def fill_closed(line: np.ndarray) -> np.ndarray:
    """Заливка только явно замкнутых петель."""
    closed = _close(line)
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m = np.zeros(line.shape, np.uint8)
    for c in cnts:
        if cv2.contourArea(c) > 500:
            cv2.drawContours(m, [c], -1, 1, thickness=cv2.FILLED)
    return _drop_small(m)


def fill_edge_aware(line: np.ndarray) -> np.ndarray:
    """Край кадра = граница. Тальк = всё, что не достижимо от свободных углов."""
    closed = _close(line)
    free = (closed == 0).astype(np.uint8)
    h, w = free.shape
    ff = np.zeros((h + 2, w + 2), np.uint8)
    for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        if free[y, x] == 1:
            cv2.floodFill(free, ff, (x, y), 2)
    talc = (free != 2).astype(np.uint8)          # линии + недостижимые камеры
    return _drop_small(talc)


def fill_edge_frame(line: np.ndarray, close_k: int = 9) -> np.ndarray:
    """Fallback для контуров, разорванных у края: рамка кадра = стена.

    Разрыв «через край» замыкается рамкой автоматически. Камеры свободного
    пространства: крупнейшая = фон породы, остальные = области оталькования
    (эксперт обводит меньшую сторону). Линии включаются в маску, рамка — нет.
    close_k=61 — для кадров, где область сливается с фоном через большой разрыв.
    """
    closed = _close(line, k=close_k)
    h, w = closed.shape
    walls = closed.copy()
    walls[:2, :] = 255; walls[-2:, :] = 255; walls[:, :2] = 255; walls[:, -2:] = 255
    free = (walls == 0).astype(np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=8)
    if n <= 1:
        return np.zeros_like(closed, np.uint8)
    bg = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    talc = (((cc > 0) & (cc != bg)) | (closed > 0)).astype(np.uint8)
    talc[:2, :] = 0; talc[-2:, :] = 0; talc[:, :2] = 0; talc[:, -2:] = 0
    return _drop_small(talc)


def fill_edge_aware_dark(line: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """edge_aware + фотометрия: оставляем только ТЁМНЫЕ камеры (тальк — тёмная фаза).

    Для кадров, где контуры+края отрезают от углов светлые сульфидные массивы.
    """
    closed = _close(line)
    free = (closed == 0).astype(np.uint8)
    h, w = free.shape
    ff = np.zeros((h + 2, w + 2), np.uint8)
    for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        if free[y, x] == 1:
            cv2.floodFill(free, ff, (x, y), 2)
    interior = (free == 1).astype(np.uint8)      # камеры (без пикселей линий)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dark_thr = np.percentile(gray, 60)           # адаптивный порог «тёмного» по кадру
    n, cc = cv2.connectedComponents(interior, connectivity=8)
    keep = np.zeros((h, w), np.uint8)
    for i in range(1, n):
        comp = cc == i
        if np.median(gray[comp]) < dark_thr:
            keep[comp] = 1
    # вернуть «рамку» линии вокруг оставленных камер, чтобы не было каёмок-дыр
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, k)
    return _drop_small(keep)


def _interior_with_frame(closed_line: np.ndarray) -> np.ndarray:
    """Свободные зоны, недостижимые от углов, при стенах «линия + рамка кадра»."""
    h, w = closed_line.shape
    walls = closed_line.copy()
    walls[:2, :] = 255; walls[-2:, :] = 255; walls[:, :2] = 255; walls[:, -2:] = 255
    lab = (walls == 0).astype(np.uint8)
    ff = np.zeros((h + 2, w + 2), np.uint8)
    for x, y in ((2, 2), (w - 3, 2), (2, h - 3), (w - 3, h - 3)):
        if lab[y, x] == 1:
            cv2.floodFill(lab, ff, (x, y), 2)
    return lab == 1


def _farthest_pair(comp: np.ndarray) -> tuple | None:
    """Два наиболее удалённых конца компоненты (по выпуклой оболочке)."""
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    pts = cv2.convexHull(np.vstack(cnts)).reshape(-1, 2)
    if len(pts) < 2:
        return None
    best, pair = -1.0, None
    for i in range(len(pts)):
        d = np.hypot(*(pts - pts[i]).T)
        j = int(d.argmax())
        if d[j] > best:
            best, pair = d[j], (tuple(pts[i]), tuple(pts[j]))
    return pair


def fill_expert_regions(line: np.ndarray) -> np.ndarray:
    """Заливка КАЖДОГО экспертного штриха отдельно, включая незамкнутые.

    Для каждой связной компоненты линии: прогрессивное дозамыкание (9→31→61→91 px,
    рамка кадра = стена); если петля так и не образовалась (широкий разрыв дуги) —
    принудительно соединяем два дальних конца штриха прямой и заливаем.
    Так «обведено экспертом» всегда превращается в область, как и задумано разметкой.
    """
    h, w = line.shape
    total = np.zeros((h, w), np.uint8)
    n, cc = cv2.connectedComponents(line.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        comp = (cc == i).astype(np.uint8)
        area_line = int(comp.sum())
        if area_line < 500:                       # обрывки/шум фломастера
            continue
        filled = None
        for k, iters in ((9, 2), (31, 1), (61, 1), (91, 1)):
            closed = _close(comp, k=k, iters=iters)
            interior = _interior_with_frame(closed)
            if interior.sum() > 2 * area_line:    # появилась настоящая внутренность
                filled = interior | (closed > 0)
                break
        if filled is None:                        # дуга: замыкаем принудительно
            pair = _farthest_pair(comp)
            if pair is not None:
                (x1, y1), (x2, y2) = pair
                ends_dist = float(np.hypot(x2 - x1, y2 - y1))
                arc_len = area_line / 12.0        # длина штриха при толщине ~12 px
                closed_arc = comp.copy() * 255
                if ends_dist <= max(400.0, 0.5 * arc_len):
                    # разрыв умеренный — прямая хорда между концами
                    cv2.line(closed_arc, pair[0], pair[1], 255, thickness=13)
                else:
                    # длинная дуга: хорда даст клин через весь кадр; замыкаем через
                    # ближайший КРАЙ кадра — область между дугой и краем
                    for (px, py) in pair:
                        d = {(px, 0): py, (px, h - 1): h - 1 - py,
                             (0, py): px, (w - 1, py): w - 1 - px}
                        tgt = min(d, key=d.get)
                        cv2.line(closed_arc, (px, py), tgt, 255, thickness=13)
                closed = _close(closed_arc.astype(bool).astype(np.uint8), k=9, iters=2)
                interior = _interior_with_frame(closed)
                cand = interior | (closed > 0)
                if cand.mean() < 0.6:             # защита от абсурдной заливки
                    filled = cand
        if filled is not None:
            total |= filled.astype(np.uint8)
    total[:2, :] = 0; total[-2:, :] = 0; total[:, :2] = 0; total[:, -2:] = 0
    return _drop_small(total)


def fill_auto(line: np.ndarray) -> np.ndarray:
    """Автовыбор заливки без ручных OVERRIDES (для инференса на размеченных файлах):
    edgeaware, при >MAX_EDGE_FRAC — closed, при пустой заливке — edge_frame."""
    m_edge = fill_edge_aware(line)
    chosen = m_edge if m_edge.mean() <= MAX_EDGE_FRAC else fill_closed(line)
    if float(chosen.mean()) < float((_close(line) > 0).mean()) + 0.01:
        chosen = fill_edge_frame(line)
    return chosen


def detect_expert_annotation(rgb: np.ndarray) -> np.ndarray | None:
    """Если на снимке есть синяя фломастерная разметка — вернуть залитую маску областей.

    Отличаем фломастер от синих минералов (ковеллин/борнит): фломастер — насыщенный
    чистый синий (B≈233) и занимает ≥0.8% кадра линиями; минералы дают ≤0.5% и тусклее.
    """
    line = blue_line_mask(rgb)
    frac = float(line.mean())
    if frac < 0.008:
        return None
    b_mean = float(rgb[..., 2][line > 0].mean())
    if b_mean < 190:                       # тусклый синий — минерал, не фломастер
        return None
    return fill_expert_regions(line)


# ---------------------------------------------------------------- группы (для сплита)

def specimen_of(filename: str) -> str:
    """Группа «один физический шлиф» для честного сплита.

    «2550374-2 10х.JPG» → 2550374 (номер аншлифа до дефиса).
    DSCNxxxx — серийные номера камеры: кластеризуем по разрыву >40 кадров.
    """
    stem = Path(filename).stem
    m = re.match(r"^(\d{6,})", stem)
    if m:
        return m.group(1)
    m = re.match(r"^DSCN(\d+)", stem, re.I)
    if m:
        return f"DSCN{m.group(1)}"               # уточняется кластеризацией в build()
    return stem


def cluster_dscn(groups: list[str], gap: int = 40) -> dict[str, str]:
    """DSCN-номера → серии по разрыву нумерации (один сеанс съёмки = один образец)."""
    nums = sorted(int(g[4:]) for g in groups if g.startswith("DSCN"))
    remap, series_start = {}, None
    prev = None
    for n in nums:
        if prev is None or n - prev > gap:
            series_start = n
        remap[f"DSCN{n}"] = f"DSCN_{series_start}"
        prev = n
    return remap


# ---------------------------------------------------------------- QC-галерея

def _font():
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except OSError:
        return ImageFont.load_default()


def _overlay(img: np.ndarray, mask: np.ndarray, color=(255, 150, 0)) -> np.ndarray:
    ov = img.copy()
    m = mask > 0
    ov[m] = (0.45 * ov[m] + 0.55 * np.array(color)).astype(np.uint8)
    return ov


def _thumb(a: np.ndarray) -> np.ndarray:
    im = Image.fromarray(a)
    im.thumbnail((10_000, ROW_H))
    return np.asarray(im)


def _process_pair(fn: str) -> dict:
    raw = np.asarray(Image.open(C.TALC_RAW_DIR / fn).convert("RGB"))
    annot = np.asarray(Image.open(C.TALC_ANNOT_DIR / fn).convert("RGB"))
    line = blue_line_mask(annot)
    m_closed = fill_closed(line)
    m_edge = fill_edge_aware(line)
    f_closed, f_edge = float(m_closed.mean()), float(m_edge.mean())

    # дефолт: per-component заливка ВСЕХ штрихов, включая незамкнутые дуги;
    # OVERRIDES решают редкие спорные кадры (проверены глазами)
    method = OVERRIDES.get(fn, "expert_regions")
    if method == "expert_regions":
        chosen = fill_expert_regions(line)
    elif method == "edgeaware":
        chosen = m_edge
    elif method == "closed":
        chosen = m_closed
    elif method == "edgeaware_dark":
        chosen = fill_edge_aware_dark(line, raw)
    elif method == "edge_frame61":
        chosen = fill_edge_frame(line, close_k=61)

    stem = Path(fn).stem
    Image.fromarray(chosen * 255).save(MASK_DIR / f"{stem}.png")

    row = np.concatenate(
        [_thumb(annot), _thumb(_overlay(raw, m_closed)), _thumb(_overlay(raw, m_edge))], axis=1)
    return {"filename": fn, "raw_path": str(C.TALC_RAW_DIR / fn),
            "mask_path": str(MASK_DIR / f"{stem}.png"),
            "specimen": specimen_of(fn), "width": chosen.shape[1], "height": chosen.shape[0],
            "frac_closed": round(f_closed, 4), "frac_edge": round(f_edge, 4),
            "method": method, "talc_frac": round(float(chosen.mean()), 4),
            "_row": row}


def build():
    import pandas as pd

    C.ensure_dirs()
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(f for f in os.listdir(C.TALC_ANNOT_DIR) if f.lower().endswith(".jpg"))
    with Pool(min(21, os.cpu_count() or 4)) as pool:
        recs = pool.map(_process_pair, files)

    # серии DSCN → нормальные образцы
    remap = cluster_dscn([r["specimen"] for r in recs])
    for r in recs:
        r["specimen"] = remap.get(r["specimen"], r["specimen"])

    # галерея: сортировка по расхождению методов, 7 строк на лист
    recs_sorted = sorted(recs, key=lambda r: -abs(r["frac_edge"] - r["frac_closed"]))
    font = _font()
    per = 7
    for p in range(0, len(recs_sorted), per):
        chunk = recs_sorted[p:p + per]
        w = max(r["_row"].shape[1] for r in chunk)
        parts = []
        for r in chunk:
            cap = Image.new("RGB", (w, 36), (255, 255, 255))
            d = ImageDraw.Draw(cap)
            d.text((10, 7), f"{r['filename']}  |  annot  |  closed {100*r['frac_closed']:.1f}%"
                            f"  |  edgeaware {100*r['frac_edge']:.1f}%   ->  {r['method']}"
                            f"  (specimen {r['specimen']})",
                   fill=(0, 0, 0), font=font)
            img = r["_row"]
            if img.shape[1] < w:
                img = np.pad(img, ((0, 0), (0, w - img.shape[1]), (0, 0)), constant_values=245)
            parts += [np.asarray(cap), img]
        sheet = np.concatenate(parts, axis=0)
        Image.fromarray(sheet).save(GALLERY_DIR / f"sheet_{p // per + 1}.png")

    df = pd.DataFrame([{k: v for k, v in r.items() if k != "_row"} for r in recs])
    df = df.sort_values("filename").reset_index(drop=True)
    df.to_csv(C.ARTIFACTS / "talc_index.csv", index=False)

    print(f"масок: {len(df)}  | методы: {df.method.value_counts().to_dict()}")
    print(f"talc_frac (выбранный): min={df.talc_frac.min():.3f} med={df.talc_frac.median():.3f} "
          f"max={df.talc_frac.max():.3f}; >10%: {(df.talc_frac > C.TALC_THRESHOLD).sum()}/{len(df)}")
    print(f"расхождение методов >5 п.п.: {(abs(df.frac_edge - df.frac_closed) > 0.05).sum()} файлов")
    print(f"группы (specimen): {df.specimen.nunique()} шт: {sorted(df.specimen.unique())}")
    print(f"галерея: {GALLERY_DIR}/sheet_*.png")
    return df


if __name__ == "__main__":
    build()
