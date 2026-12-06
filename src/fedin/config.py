from pathlib import Path
from utils.config import Config

BASE = Config()
DATASETS = ('PROTEINS', 'NCI1')
SEEDS = (0, 1, 2, 3, 4)
RESULTS_DIR = Path(__file__).parent / 'results'
CORE = ('c0', 'c1', 'c2', 'c2a', 'c3', 'c4', 'c5', 'c5_uniform', 'c5_random', 'c7', 'd1', 'd2', 'd3', 'd4')
COMPARISONS = (('c1','c0'), ('c2a','c1'), ('c2','c2a'), ('c2','c0'), ('c3','c0'), ('c4','c0'),
               ('c5','c1'), ('c5_uniform','c1'), ('c5_random','c1'), ('c5','c5_uniform'), ('c5','c5_random'),
               ('c5_embedding','c1'), ('c5_combined','c1'), ('c6','c0'), ('c6','c6_fixed'), ('c7','c0'),
               ('d1','c0'), ('d2','c0'), ('d3','c0'), ('d4','c0'))
