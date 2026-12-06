from fedin.experiments.base import Experiment
from fedin.losses import info_nce, nt_xent, symmetric_info_nce, vicreg

EXPERIMENTS = {
    'c0': Experiment('Оригинальный GraphCL'),
    'c1': Experiment('InfoNCE', loss=info_nce),
    'c2': Experiment('NT-Xent', loss=nt_xent),
    'c2a': Experiment('Симметричный InfoNCE', loss=symmetric_info_nce),
    'c3': Experiment('Температура 0.1', temperature=.1),
    'c4': Experiment('Температура 0.5', temperature=.5),
    'c5': Experiment('Структурное взвешивание', loss=info_nce, weight_mode='structure'),
    'c5_uniform': Experiment('Контроль одинаковых весов', loss=info_nce, weight_mode='uniform'),
    'c5_random': Experiment('Контроль переставленных весов', loss=info_nce, weight_mode='random'),
    'c5_embedding': Experiment('Веса по эмбеддингам', loss=info_nce, weight_mode='embedding'),
    'c5_combined': Experiment('Комбинированные веса', loss=info_nce, weight_mode='combined'),
    'c6': Experiment('Cosine temperature schedule', schedule=True),
    'c6_fixed': Experiment('Контроль средней температуры 0.3', temperature=.3),
    'c7': Experiment('VICReg', loss=vicreg),
    'd1': Experiment('Без head', head='identity'),
    'd2': Experiment('Линейный head', head='linear'),
    'd3': Experiment('Проекция 96 → 32', head='bottleneck'),
    'd4': Experiment('Residual head', head='residual'),
}
