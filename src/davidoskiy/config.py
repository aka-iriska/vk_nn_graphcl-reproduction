from pathlib import Path

from utils.config import Config

BASE = Config()

# TODO(davidoskiy): здесь задаются параметры вариантов эксперимента B

RESULTS_DIR = Path(__file__).parent / "results"
