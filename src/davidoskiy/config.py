from pathlib import Path

from utils.config import Config

# опубликованный unsupervised_TU: random2, удаление 10% вершин, подграф около 20%
BASE = Config()

DATASETS = ("PROTEINS", "NCI1")
SEEDS = (0, 1, 2, 3, 4)

# код авторов; с ним сравниваются B1, B2 и B4
BASELINE = "base"

# порядок здесь — порядок строк в таблицах
VARIANTS = ("base", "b1", "b2", "b3", "b4", "b5", "b6")

# (что берём, из чего вычитаем). Пары выбраны до расчёта, в каждой меняется одна вещь.
# B1 и B2 — приоритет 1, B3 — приоритет 2, B4 и B5 — приоритет 3, B6 дополнительный.
COMPARISONS = (
    ("b1", "base"),
    ("b2", "base"),
    ("b3", "b1"),
    ("b4", "base"),
    ("b5", "b4"),
    ("b6", "b1"),
)

PRIORITIES = {
    ("b1", "base"): "1",
    ("b2", "base"): "1",
    ("b3", "b1"): "2",
    ("b4", "base"): "3",
    ("b5", "b4"): "3",
    ("b6", "b1"): "дополнительно",
}

RESULTS_DIR = Path(__file__).parent / "results"
