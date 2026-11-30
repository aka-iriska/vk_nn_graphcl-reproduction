from pathlib import Path

from utils.config import Config

BASE = Config()

# TODO(fedin): здесь задаются параметры вариантов эксперимента C

RESULTS_DIR = Path(__file__).parent / "results"
