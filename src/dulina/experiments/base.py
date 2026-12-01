from collections.abc import Mapping
from dataclasses import dataclass, field

from utils.method.model import GraphCL
from utils.pipeline.train import ModelBuilder


@dataclass(frozen=True)
class Experiment:
    """Один эксперимент: чем он отличается от original.

    :param title: Название в таблицах.
    :param build_model: Строит сеть; по умолчанию сеть авторов.
    :param config_changes: Поля Config, которые эксперимент меняет.
    """

    title: str
    build_model: ModelBuilder = GraphCL
    config_changes: Mapping = field(default_factory=dict)
