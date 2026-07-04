"""Конфигурация проекта solution — Задача 3 «Скажи мне, кто твой шлиф».

Новый проект «с нуля»: не использует код/артефакты из hackathon/.
Сырые данные — общие, read-only: /home/nornikel/data/shlif.
"""
from pathlib import Path

SEED = 42

# --- Пути ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]      # /home/nornikel/solution
DATA_ROOT = Path("/home/nornikel/data/shlif")           # сырые данные (не менять!)
ARTIFACTS = PROJECT_ROOT / "artifacts"                  # производные: маски, индексы, плитки
REPORTS = PROJECT_ROOT / "reports"                      # галереи QC, метрики, демо
CHECKPOINTS = PROJECT_ROOT / "checkpoints"              # веса моделей

PART1 = DATA_ROOT / "Фото руд по сортам. ч1"
PART2 = DATA_ROOT / "Фото руд по сортам. ч2"
PANORAMAS_DIR = DATA_ROOT / "Панорамы"
TALC_RAW_DIR = PART1 / "Оталькованные руды"             # чистые фото (вход модели)
TALC_ANNOT_DIR = TALC_RAW_DIR / "Области оталькования"  # те же фото с синими контурами (GT)

# --- Классы сегментации ---
# индекс канала: 0=фон/порода, 1=обычные срастания, 2=тонкие срастания, 3=тальк
CLASSES = ["background", "ordinary", "thin", "talc"]
PALETTE = {                       # RGB для оверлеев
    "ordinary": (0, 200, 0),      # зелёный
    "thin": (230, 40, 40),        # красный
    "talc": (40, 90, 255),        # синий
}

# --- Экспертное правило сорта ---
TALC_THRESHOLD = 0.10             # тальк > 10% площади → «оталькованная»
GRADES = ["рядовая", "труднообогатимая", "оталькованная"]
# «тонкие» (ч2) и «труднообогатимые» (ч1) — один сорт (подтверждено md5-дублями между папками)


def ensure_dirs() -> None:
    for p in (ARTIFACTS, REPORTS, CHECKPOINTS):
        p.mkdir(parents=True, exist_ok=True)
