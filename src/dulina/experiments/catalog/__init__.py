from dulina.config import ORIGINAL
from dulina.experiments.catalog.graphnorm import GRAPHNORM
from dulina.experiments.catalog.layers5 import LAYERS5
from dulina.experiments.catalog.original import BASELINE
from dulina.experiments.catalog.pooling import POOLING

# порядок здесь это порядок строк в таблицах; в каждом эксперименте меняется что-то одно
EXPERIMENTS = {
    ORIGINAL: BASELINE,
    "graphnorm": GRAPHNORM,
    "layers5": LAYERS5,
    "pooling": POOLING,
}
