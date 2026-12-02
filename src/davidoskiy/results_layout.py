from pathlib import Path


def experiment_dir(results_dir: str | Path, name: str) -> Path:
    """Папка одного варианта внутри общей папки результатов."""
    return Path(results_dir) / name
