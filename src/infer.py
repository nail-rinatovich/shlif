"""Инференс сегментации на изображении любого размера (фото и панорамы до ~600 Мп).

Схема: тайлы 512 с перекрытием → softmax-вероятности с оконным весом (Hann) в
аккумулятор → argmax → класс-карта. Из карты — доли площадей и вердикт по
ЭКСПЕРТНОМУ ПРАВИЛУ (не по классификатору):

    тальк > 10% площади               → «оталькованная»
    иначе тонких срастаний > обычных  → «труднообогатимая»
    иначе                             → «рядовая»

Запуск (примеры):
    python3 -m src.infer --input "/home/nornikel/data/shlif/Панорамы/13.jpg"
    python3 -m src.infer --input <папка> --limit 5
Выход: reports/infer/<имя>/ {overlay.jpg, class_map.png, result.json}
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image

from src import config as C

Image.MAX_IMAGE_PIXELS = None
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
N_CLASSES = len(C.CLASSES)


def load_model(ckpt_path: Path = None, device: str = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        # на малых VPS: меньше потоков = меньше рабочих буферов BLAS (и не медленнее)
        torch.set_num_threads(max(1, min(8, _avail_cpus())))
    ckpt = torch.load(ckpt_path or (C.CHECKPOINTS / "seg_best.pt"),
                      map_location=device, weights_only=True)
    model = smp.Unet(ckpt["encoder"], encoder_weights=None,
                     in_channels=3, classes=N_CLASSES)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), device


def load_talc_model(device: str, prefer_final: bool = True):
    """Full-frame модель талька. Продукт (prefer_final) берёт talc_final.pt —
    модель, обученную на всех 42 размеченных кадрах; честная оценка (evaluate)
    использует talc_best.pt, не видевший val-серию."""
    p = C.CHECKPOINTS / "talc_final.pt"
    if not (prefer_final and p.exists()):
        p = C.CHECKPOINTS / "talc_best.pt"
    if not p.exists():
        return None
    ckpt = torch.load(p, map_location=device, weights_only=True)
    model = smp.Unet(ckpt["encoder"], encoder_weights=None, in_channels=3, classes=1)
    model.load_state_dict(ckpt["state_dict"])
    model.frame_size = ckpt.get("size", 768)
    return model.to(device).eval()


@torch.no_grad()
def predict_talc(model, device, rgb: np.ndarray, win: int = 3072,
                 stride: int = 2560) -> np.ndarray:
    """Маска талька: скользящее окно ~масштаба обучающего кадра, даунскейл до 768.

    Обычное фото (≤ win) обрабатывается одним окном — ровно как при обучении;
    панорама режется на крупные окна с перекрытием, вероятности усредняются.
    """
    size = getattr(model, "frame_size", 768)
    h, w = rgb.shape[:2]
    if max(h, w) <= win:
        coords = [(0, 0, w, h)]
    else:
        xs = sorted({min(x, max(w - win, 0)) for x in range(0, max(w - win, 0) + stride, stride)})
        ys = sorted({min(y, max(h - win, 0)) for y in range(0, max(h - win, 0) + stride, stride)})
        coords = [(x, y, min(win, w - x), min(win, h - y)) for y in ys for x in xs]

    acc = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    for x, y, ww, hh in coords:
        crop = rgb[y:y + hh, x:x + ww]
        scale = size / max(hh, ww)
        rh, rw = max(1, round(hh * scale)), max(1, round(ww * scale))
        small = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_AREA)
        pad = np.zeros((size, size, 3), np.uint8)
        pad[:rh, :rw] = small
        arr = pad.astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        x_t = torch.from_numpy(arr.transpose(2, 0, 1)[None]).to(device)
        with torch.amp.autocast("cuda", enabled=device == "cuda"):
            prob = torch.sigmoid(model(x_t))[0, 0].float().cpu().numpy()
        prob_full = cv2.resize(prob[:rh, :rw], (ww, hh), interpolation=cv2.INTER_LINEAR)
        acc[y:y + hh, x:x + ww] += prob_full
        cnt[y:y + hh, x:x + ww] += 1
    return (acc / np.maximum(cnt, 1)) > 0.5


# ---------------------------------------------------------------- CPU multiprocess
# Панорама на CPU: одиночный forward не масштабируется дальше ~8 потоков, поэтому
# большие изображения режем на горизонтальные ПОЛОСЫ и считаем их пулом процессов.
# Контекст строго spawn + shared memory: fork после инициализации torch дедлочит
# OpenMP-пулы (воркеры зависают на первом forward). Каждый воркер один раз грузит
# модели с диска в initializer.

_MP: dict = {}                 # глобалы воркеров (заполняются в _mp_init)
_STRIP_OVERLAP = 256           # перекрытие полос; стык режется по центру перекрытия


def _mp_init(shm_name: str, shape: tuple, threads: int, want_tile: bool, want_talc: bool):
    from multiprocessing import shared_memory
    torch.set_num_threads(threads)
    shm = shared_memory.SharedMemory(name=shm_name)
    _MP["shm"] = shm                                   # держим ссылку, иначе GC отцепит
    _MP["rgb"] = np.ndarray(shape, dtype=np.uint8, buffer=shm.buf)
    if want_tile:
        ckpt = torch.load(C.CHECKPOINTS / "seg_best.pt", map_location="cpu",
                          weights_only=True)
        m = smp.Unet(ckpt["encoder"], encoder_weights=None, in_channels=3,
                     classes=N_CLASSES)
        m.load_state_dict(ckpt["state_dict"])
        _MP["tile_model"] = m.eval()
    if want_talc:
        _MP["talc_model"] = load_talc_model("cpu")


def _strip_worker(args):
    i, y0, y1 = args
    with torch.inference_mode():
        cls = predict_map(_MP["tile_model"], "cpu", _MP["rgb"][y0:y1], batch=16)
    return i, y0, y1, cls


def _talc_win_worker(args):
    x, y, ww, hh = args
    model = _MP["talc_model"]
    size = getattr(model, "frame_size", 768)
    crop = _MP["rgb"][y:y + hh, x:x + ww]
    scale = size / max(hh, ww)
    rh, rw = max(1, round(hh * scale)), max(1, round(ww * scale))
    small = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_AREA)
    pad = np.zeros((size, size, 3), np.uint8)
    pad[:rh, :rw] = small
    arr = (pad.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    with torch.inference_mode():
        prob = torch.sigmoid(model(
            torch.from_numpy(arr.transpose(2, 0, 1)[None])))[0, 0].numpy()
    return x, y, ww, hh, prob[:rh, :rw].astype(np.float16)


class _ShmImage:
    """rgb в shared memory на время работы пула (для spawn-воркеров)."""

    def __init__(self, rgb: np.ndarray):
        from multiprocessing import shared_memory
        self.shm = shared_memory.SharedMemory(create=True, size=rgb.nbytes)
        view = np.ndarray(rgb.shape, dtype=np.uint8, buffer=self.shm.buf)
        view[:] = rgb
        self.name, self.shape = self.shm.name, rgb.shape

    def close(self):
        self.shm.close()
        self.shm.unlink()


def _avail_cpus() -> int:
    import os
    try:
        return len(os.sched_getaffinity(0))    # уважает taskset/cgroups
    except AttributeError:
        return os.cpu_count() or 8


def _cpu_pool_shape() -> tuple[int, int]:
    cpu = _avail_cpus()
    workers = max(1, min(10, cpu // 6))
    return workers, max(1, cpu // workers - 1)


def _predict_both_cpu_mp(rgb: np.ndarray, talc_on: bool, win: int = 3072,
                         stride: int = 2560) -> tuple[np.ndarray, np.ndarray | None]:
    """Оба прохода одним spawn-пулом: полосы (tile-модель) + окна (тальк)."""
    import multiprocessing as mp
    h, w = rgb.shape[:2]
    workers, threads = _cpu_pool_shape()

    n_strips = max(2, min(workers * 2, h // 1500))
    edges = np.linspace(0, h, n_strips + 1).astype(int)
    strip_jobs = [(i, max(0, edges[i] - _STRIP_OVERLAP), min(h, edges[i + 1] + _STRIP_OVERLAP))
                  for i in range(n_strips)]

    talc_jobs = []
    if talc_on:
        if max(h, w) <= win:
            talc_jobs = [(0, 0, w, h)]
        else:
            xs = sorted({min(x, max(w - win, 0))
                         for x in range(0, max(w - win, 0) + stride, stride)})
            ys = sorted({min(y, max(h - win, 0))
                         for y in range(0, max(h - win, 0) + stride, stride)})
            talc_jobs = [(x, y, min(win, w - x), min(win, h - y)) for y in ys for x in xs]

    shm = _ShmImage(rgb)
    out = np.zeros((h, w), np.uint8)
    acc = np.zeros((h, w), np.float32) if talc_on else None
    cnt = np.zeros((h, w), np.uint8) if talc_on else None
    ctx = mp.get_context("spawn")
    try:
        with ctx.Pool(workers, initializer=_mp_init,
                      initargs=(shm.name, shm.shape, threads, True, talc_on)) as pool:
            talc_async = (pool.map_async(_talc_win_worker, talc_jobs, chunksize=2)
                          if talc_jobs else None)
            for i, y0, y1, cls in pool.imap_unordered(_strip_worker, strip_jobs):
                v0 = edges[i] - y0                 # валидная зона внутри полосы
                v1 = cls.shape[0] - (y1 - edges[i + 1])
                out[edges[i]:edges[i + 1]] = cls[v0:v1]
            if talc_async is not None:
                for x, y, ww, hh, prob_small in talc_async.get():
                    prob = cv2.resize(prob_small.astype(np.float32), (ww, hh),
                                      interpolation=cv2.INTER_LINEAR)
                    acc[y:y + hh, x:x + ww] += prob
                    cnt[y:y + hh, x:x + ww] += 1
    finally:
        shm.close()
    talc = (acc / np.maximum(cnt, 1)) > 0.5 if talc_on else None
    return out, talc


def compute_class_map(tile_model, talc_model, device, rgb: np.ndarray) -> np.ndarray:
    """Итоговая карта: срастания от tile-модели, тальк — от full-frame модели поверх."""
    big_cpu = (device == "cpu" and rgb.size > 3 * 30e6 and _avail_cpus() >= 12)
    if big_cpu:
        cls_map, talc = _predict_both_cpu_mp(rgb, talc_on=talc_model is not None)
    else:
        cls_map = predict_map(tile_model, device, rgb)
        talc = predict_talc(talc_model, device, rgb) if talc_model is not None else None
    if talc is not None:
        cls_map[cls_map == 3] = 0          # черновой тальк tile-модели убираем
        cls_map[talc] = 3                  # регионы full-frame модели поверх
    return cls_map


def _hann2d(size: int) -> np.ndarray:
    w = np.hanning(size + 2)[1:-1].astype(np.float32)
    return np.clip(np.outer(w, w), 1e-3, None)


@torch.no_grad()
def predict_map(model, device, rgb: np.ndarray, tile: int = 512, overlap: int = 128,
                batch: int = 48) -> np.ndarray:
    """Класс-карта (uint8 H×W) для изображения произвольного размера."""
    if device == "cpu":
        batch = min(batch, 8)      # большие батчи на CPU не быстрее, но раздувают память (OOM)
    h, w = rgb.shape[:2]
    stride = tile - overlap
    xs = sorted({min(x, max(w - tile, 0)) for x in range(0, max(w - tile, 0) + stride, stride)})
    ys = sorted({min(y, max(h - tile, 0)) for y in range(0, max(h - tile, 0) + stride, stride)})

    acc = np.zeros((N_CLASSES, h, w), np.float32)
    wsum = np.zeros((h, w), np.float32)
    win = _hann2d(tile)

    coords = [(x, y) for y in ys for x in xs]
    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        tiles = []
        for x, y in chunk:
            t = rgb[y:y + tile, x:x + tile]
            if t.shape[:2] != (tile, tile):                      # края маленьких фото
                pad = np.zeros((tile, tile, 3), rgb.dtype)
                pad[:t.shape[0], :t.shape[1]] = t
                t = pad
            tiles.append(t)
        arr = np.stack(tiles).astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        x_t = torch.from_numpy(arr.transpose(0, 3, 1, 2)).to(device)
        with torch.amp.autocast("cuda", enabled=device == "cuda"):
            prob = torch.softmax(model(x_t), 1).float().cpu().numpy()
        for (x, y), p in zip(chunk, prob):
            th = min(tile, h - y); tw = min(tile, w - x)
            acc[:, y:y + th, x:x + tw] += p[:, :th, :tw] * win[:th, :tw]
            wsum[y:y + th, x:x + tw] += win[:th, :tw]
    return (acc / np.maximum(wsum, 1e-6)).argmax(0).astype(np.uint8)


# ---------------------------------------------------------------- правило и отчёт

def phase_shares(cls_map: np.ndarray) -> dict:
    n = cls_map.size
    ordinary = float((cls_map == 1).sum()) / n
    thin = float((cls_map == 2).sum()) / n
    talc = float((cls_map == 3).sum()) / n
    sulf = ordinary + thin
    return {
        "ordinary_frac": ordinary, "thin_frac": thin, "talc_frac": talc,
        "sulfide_frac": sulf,
        "ordinary_share_of_sulfides": ordinary / sulf if sulf else 0.0,
        "thin_share_of_sulfides": thin / sulf if sulf else 0.0,
    }


def apply_rule(sh: dict) -> dict:
    """Экспертное правило: возвращает вердикт + какое условие сработало."""
    talc_pct = 100 * sh["talc_frac"]
    thin_pct = 100 * sh["thin_share_of_sulfides"]
    if sh["talc_frac"] > C.TALC_THRESHOLD:
        verdict, rule = "оталькованная", (
            f"тальк {talc_pct:.1f}% > {100 * C.TALC_THRESHOLD:.0f}% площади")
    elif sh["thin_frac"] > sh["ordinary_frac"]:
        verdict, rule = "труднообогатимая", (
            f"тальк {talc_pct:.1f}% ≤ {100 * C.TALC_THRESHOLD:.0f}%; тонкие срастания "
            f"преобладают ({thin_pct:.0f}% сульфидной массы)")
    else:
        verdict, rule = "рядовая", (
            f"тальк {talc_pct:.1f}% ≤ {100 * C.TALC_THRESHOLD:.0f}%; обычные срастания "
            f"преобладают ({100 - thin_pct:.0f}% сульфидной массы)")
    return {"verdict": verdict, "rule": rule}


ZONE_COLORS = {                      # цвет зоны по локальному вердикту правила
    "рядовая": (51, 192, 77),
    "труднообогатимая": (240, 160, 32),
    "оталькованная": (40, 100, 230),
    "нет руды": (110, 110, 110),
}


def make_zone_map(rgb: np.ndarray, cls_map: np.ndarray, n_blocks: int = 8,
                  alpha: float = 0.45, max_side: int = 1600) -> tuple[Image.Image, dict]:
    """Карта зон: изображение делится на блоки ~n_blocks по длинной стороне,
    каждый блок красится по ЛОКАЛЬНОМУ вердикту правила. Возвращает (картинка,
    счётчик зон по типам). Геологу видно, где именно оталькованные участки."""
    h, w = cls_map.shape
    block = max(256, int(max(h, w) / n_blocks))
    ov = rgb.copy()
    counts = {k: 0 for k in ZONE_COLORS}
    for y in range(0, h, block):
        for x in range(0, w, block):
            sub = cls_map[y:y + block, x:x + block]
            sh = phase_shares(sub)
            if sh["sulfide_frac"] + sh["talc_frac"] < 0.005:
                verdict = "нет руды"
            else:
                verdict = apply_rule(sh)["verdict"]
            counts[verdict] += 1
            color = np.array(ZONE_COLORS[verdict], np.float32)
            zone = ov[y:y + block, x:x + block]
            ov[y:y + block, x:x + block] = ((1 - alpha) * zone + alpha * color).astype(np.uint8)
            # тонкая рамка блока
            ov[y:y + block, x:min(x + 2, w)] = 235
            ov[y:min(y + 2, h), x:x + block] = 235
    im = Image.fromarray(ov)
    im.thumbnail((max_side, max_side))
    return im, counts


def make_overlay(rgb: np.ndarray, cls_map: np.ndarray, alpha: float = 0.55,
                 max_side: int = 2400) -> Image.Image:
    pal = np.zeros((N_CLASSES, 3), np.uint8)
    for i, name in enumerate(C.CLASSES):
        pal[i] = C.PALETTE.get(name, (0, 0, 0))
    ov = rgb.copy()
    m = cls_map > 0
    ov[m] = ((1 - alpha) * ov[m] + alpha * pal[cls_map[m]]).astype(np.uint8)
    im = Image.fromarray(ov)
    im.thumbnail((max_side, max_side))
    return im


def analyze_image(path: str | Path, model=None, device=None,
                  out_dir: Path | None = None, save: bool = True,
                  talc_model=None) -> dict:
    """Полный цикл: файл → класс-карта → доли → вердикт (+ артефакты на диск)."""
    if model is None:
        model, device = load_model()
        talc_model = load_talc_model(device)
    t0 = time.time()
    img = Image.open(path)
    w0, h0 = img.size
    # ВАЖНО: панорамы обрабатываем в полном разрешении — draft 1/2 уменьшает зёрна
    # в пикселях, сдвигает морфологию в «тонкие» и глушит тальк (проверено на 9.jpg:
    # draft 8.9% -> full 15.6% талька). 570 Мп ~ 60-90 c на A40, лимит ТЗ 5 мин.
    rgb = np.asarray(img.convert("RGB"))
    cls_map = compute_class_map(model, talc_model, device, rgb)
    # файл с экспертной синей разметкой (из «Области оталькования»)? Тогда доля талька —
    # по контурам эксперта, а не по модели: это «лист с ответами», модель на нём не училась
    expert = None
    if rgb.size < 3 * 40e6:                       # панорамы разметки не содержат
        from src.talc_masks import detect_expert_annotation
        expert = detect_expert_annotation(rgb)
    if expert is not None:
        cls_map[cls_map == 3] = 0
        cls_map[expert > 0] = 3
    sh = phase_shares(cls_map)
    res = {"file": str(path), "width": w0, "height": h0,
           "processed_at_scale": rgb.shape[1] / w0,
           "annotated_input": expert is not None,
           **{k: round(v, 5) for k, v in sh.items()}, **apply_rule(sh),
           "seconds": round(time.time() - t0, 1)}
    if save:
        out = out_dir or (C.REPORTS / "infer" / Path(path).stem)
        out.mkdir(parents=True, exist_ok=True)
        make_overlay(rgb, cls_map).save(out / "overlay.jpg", quality=90)
        Image.fromarray(cls_map).save(out / "class_map.png")
        (out / "result.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2))
        res["out_dir"] = str(out)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="файл или папка")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ckpt", default=None)
    args = ap.parse_args()

    model, device = load_model(Path(args.ckpt) if args.ckpt else None)
    talc_model = load_talc_model(device)
    p = Path(args.input)
    files = ([p] if p.is_file() else
             sorted(q for q in p.iterdir() if q.suffix.lower() in (".jpg", ".jpeg", ".bmp", ".png")))
    if args.limit:
        files = files[:args.limit]
    for f in files:
        r = analyze_image(f, model, device, talc_model=talc_model)
        print(f"{f.name}: {r['verdict']}  (тальк {100*r['talc_frac']:.1f}%, "
              f"обычн {100*r['ordinary_frac']:.1f}%, тонк {100*r['thin_frac']:.1f}%) "
              f"[{r['seconds']}s]  правило: {r['rule']}")


if __name__ == "__main__":
    main()
