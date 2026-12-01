from pathlib import Path

from utils.config import Config

# значения авторов
BASE = Config()

DATASETS = ("PROTEINS", "NCI1")
SEEDS = (0, 1, 2, 3, 4)

# какую долю меток из обучающей части фолда видит SVM; 100% это основной результат
LABEL_FRACTIONS = (0.1, 0.3)

# ключ эксперимента с сетью авторов, с ним сравниваются остальные
ORIGINAL = "original"

# от простых планок без нейросети к полному методу
VARIANTS = ("majority", "graph_stats", "untrained", "batchnorm_only", "graphcl_recalibrated", "graphcl")

# у этих вариантов результат берётся после последней эпохи, у остальных эпоха нулевая
TRAINED_VARIANTS = ("graphcl_recalibrated", "graphcl")

# (что берём, из чего вычитаем); первое сравнение главное и выбрано до получения результатов
COMPARISONS = (
    ("graphcl_recalibrated", "batchnorm_only"),
    ("graphcl", "batchnorm_only"),
    ("batchnorm_only", "untrained"),
    ("batchnorm_only", "graph_stats"),
    ("graphcl", "graph_stats"),
)

RESULTS_DIR = Path(__file__).parent / "results"
