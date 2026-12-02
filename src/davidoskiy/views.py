from collections.abc import Sequence

from torch_geometric.data import Data

from utils.method.augmentations import Augmentation
from utils.method.views import clean_view, random_augment


def both_views(graph: Data, pool: Sequence[Augmentation]) -> tuple[Data, Data]:
    """Два независимых аугментированных вида одного графа.

    В статье из пула дважды берётся аугментация. В unsupervised_TU/aug.py меняется только второй вид,
    первый остаётся исходным графом. Оба результата очищаются так же, как аугментированный вид авторов:
    без петель и без вершин, у которых не осталось рёбер.
    """
    first = clean_view(random_augment(graph, pool))
    second = clean_view(random_augment(graph, pool))

    return first, second
