from davidoskiy.augmentations import pool_growing, pool_with_added_edges
from davidoskiy.config import BASELINE as BASELINE_NAME
from davidoskiy.experiments.base import Experiment
from davidoskiy.views import both_views

# код авторов: random2, удаление 10% вершин, подграф без пополнения соседей, первый вид исходный
BASELINE = Experiment("код авторов")

# B1. В приложении после каждой новой вершины кандидаты пополняются её соседями.
# В опубликованном subgraph результат union не сохраняется.
B1 = Experiment("подграф пополняет соседей", make_pool=pool_growing)

# B2. В статье по умолчанию удаляется 20% вершин, в коде — 10%.
B2 = Experiment("удаление 20% вершин", config_changes={"drop_ratio": 0.2})

# B3. В статье аугментируются оба вида. Сравнивается с B1, поэтому подграф уже с пополнением.
B3 = Experiment("оба вида аугментированы", make_pool=pool_growing, make_views=both_views)

# B4. К удалению вершин и подграфу из кода авторов добавляется удаление рёбер.
B4 = Experiment("ещё удаление рёбер", config_changes={"pool": "random3"})

# B5. Та же третья аугментация, но рёбра ещё и добавляются. Подграф как в коде авторов.
B5 = Experiment("ещё удаление и добавление рёбер", make_pool=pool_with_added_edges)

# B6. В примере соавтора из issue #24 подграф берёт 80% вершин. Рост подграфа как в B1.
B6 = Experiment("подграф из 80% вершин", config_changes={"subgraph_ratio": 0.8}, make_pool=pool_growing)

# порядок здесь — порядок строк в таблицах; у каждого варианта одна отличительная черта
EXPERIMENTS = {
    BASELINE_NAME: BASELINE,
    "b1": B1,
    "b2": B2,
    "b3": B3,
    "b4": B4,
    "b5": B5,
    "b6": B6,
}
