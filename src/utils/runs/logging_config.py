import logging
import sys


def configure_logging() -> None:
    """Включает вывод сообщений проекта в терминале или ячейке ноутбука."""
    logger = logging.getLogger("graphcl")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Ячейку подготовки можно запускать повторно.
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
