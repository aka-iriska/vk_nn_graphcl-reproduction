from dataclasses import dataclass
from utils.method.losses import LossFunction, original_loss


@dataclass(frozen=True)
class Experiment:
    title: str
    loss: LossFunction = original_loss
    temperature: float = .2
    head: str = 'original'
    weight_mode: str | None = None
    schedule: bool = False
