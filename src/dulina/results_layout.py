from pathlib import Path

from dulina.config import TRAINED_VARIANTS


def variant_epoch(variant: str, final_epoch: int) -> int:
    """Возвращает эпоху результата варианта: у обученных последнюю, у остальных нулевую."""
    return final_epoch if variant in TRAINED_VARIANTS else 0


def experiment_dir(results_dir: str | Path, name: str) -> Path:
    """Возвращает папку эксперимента внутри общей папки результатов."""
    return Path(results_dir) / name


def labels_path(results_dir: str | Path, fraction: float) -> Path:
    """Возвращает путь к CSV с результатами для одной доли меток."""
    percent = round(100 * fraction)

    path = Path(results_dir) / f"labels_{percent}.csv"
    return path
