from pathlib import Path

from utils.config import Config

# эксперимент A использует значения авторов без изменений
BASE = Config()

DATASETS = ("PROTEINS", "NCI1")
SEEDS = (0, 1, 2, 3, 4)

# какую долю меток из обучающей части фолда видит SVM; 100% это основной результат
LABEL_FRACTIONS = (0.1, 0.3)

# от простых планок без нейросети к полному методу
VARIANTS = ("majority", "graph_stats", "untrained", "batchnorm_only", "graphcl_recalibrated", "graphcl")

# у этих вариантов результат берётся после последней эпохи, у остальных эпоха нулевая
TRAINED_VARIANTS = ("graphcl_recalibrated", "graphcl")

# (название, что берём, из чего вычитаем); главное сравнение выбрано до получения результатов
COMPARISONS = (
    ("вклад весов (главное)", "graphcl_recalibrated", "batchnorm_only"),
    ("метод целиком", "graphcl", "batchnorm_only"),
    ("настройка BatchNorm без обучения", "batchnorm_only", "untrained"),
    ("необученная сеть против простых признаков", "batchnorm_only", "graph_stats"),
    ("обученная сеть против простых признаков", "graphcl", "graph_stats"),
)

# точность и разброс GraphCL из таблицы 4 статьи, в процентах
PAPER_RESULTS = {"PROTEINS": (74.39, 0.45), "NCI1": (77.87, 0.41)}

RESULTS_DIR = Path(__file__).parent / "results"
