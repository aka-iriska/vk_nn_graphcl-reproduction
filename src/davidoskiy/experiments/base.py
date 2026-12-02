from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from utils.config import Config
from utils.method.augmentations import Augmentation
from utils.method.views import ViewMaker, original_views

PoolBuilder = Callable[[Config], list[Augmentation]]


@dataclass(frozen=True)
class Experiment:
    """Один вариант аугментаций.

    :param title: Название в таблицах.
    :param config_changes: Поля Config, которые вариант меняет.
    :param make_pool: Собирает аугментации. Если не задан, их собирает общий build_pool из config.pool.
    :param make_views: Как из графа получить два вида.
    """

    title: str
    config_changes: Mapping = field(default_factory=dict)
    make_pool: PoolBuilder | None = None
    make_views: ViewMaker = original_views
