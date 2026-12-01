from dataclasses import dataclass, replace

from davidoskiy.config import COMPARISONS, PRIORITIES, VARIANTS
from davidoskiy.experiments.catalog import EXPERIMENTS
from davidoskiy.results_layout import experiment_dir
from utils.config import Config
from utils.method.augmentations import build_pool


@dataclass(frozen=True)
class Description:
    """Чем вариант отличается: имена аугментаций, их доли, виды и поля Config."""

    names: tuple[str, ...]
    ratios: tuple[float, ...]
    views: str
    drop_ratio: float
    subgraph_ratio: float
    pool_name: str


def describe(name: str) -> Description:
    """Собирает фактический набор аугментаций варианта."""
    experiment = EXPERIMENTS[name]
    config = replace(Config(), **experiment.config_changes)
    pool = build_pool(config) if experiment.make_pool is None else experiment.make_pool(config)

    names = tuple(item.func.__name__ for item in pool)
    ratios = tuple(item.keywords["ratio"] for item in pool)
    description = Description(
        names,
        ratios,
        experiment.make_views.__name__,
        config.drop_ratio,
        config.subgraph_ratio,
        config.pool,
    )
    return description


def test_variant_order_and_comparisons_are_registered():
    """Список вариантов, пары сравнения и приоритеты совпадают и покрывают все изменения."""
    assert list(EXPERIMENTS) == list(VARIANTS)
    assert [left for left, _ in COMPARISONS] == ["b1", "b2", "b3", "b4", "b5", "b6"]
    assert [right for _, right in COMPARISONS] == ["base", "base", "b1", "base", "b4", "b1"]
    assert set(PRIORITIES) == set(COMPARISONS)

    titles = [experiment.title for experiment in EXPERIMENTS.values()]
    assert len(titles) == len(set(titles))


def test_each_variant_changes_one_thing():
    """Отличие каждого варианта от его пары сравнения ровно то, которое задано в работе."""
    base = describe("base")
    b1 = describe("b1")
    b2 = describe("b2")
    b3 = describe("b3")
    b4 = describe("b4")
    b5 = describe("b5")
    b6 = describe("b6")

    assert base.names == ("drop_nodes", "subgraph")
    assert base.ratios == (0.1, 0.2)
    assert base.views == "original_views"
    assert base.pool_name == "random2"

    assert b1.views == base.views
    assert b1.drop_ratio == base.drop_ratio
    assert b1.subgraph_ratio == base.subgraph_ratio
    assert b1.names == ("drop_nodes", "growing_subgraph")
    assert b1.ratios == base.ratios

    assert b2.names == base.names
    assert b2.views == base.views
    assert b2.subgraph_ratio == base.subgraph_ratio
    assert b2.pool_name == base.pool_name
    assert b2.drop_ratio == 0.2
    assert b2.ratios == (0.2, 0.2)

    assert b3.names == b1.names
    assert b3.ratios == b1.ratios
    assert b3.drop_ratio == b1.drop_ratio
    assert b3.subgraph_ratio == b1.subgraph_ratio
    assert b3.views == "both_views"

    assert b4.names == ("drop_nodes", "permute_edges", "subgraph")
    assert b4.ratios == (0.1, 0.1, 0.2)
    assert b4.views == base.views
    assert b4.drop_ratio == base.drop_ratio
    assert b4.subgraph_ratio == base.subgraph_ratio
    assert b4.pool_name == "random3"

    assert b5.names == ("drop_nodes", "perturb_edges", "subgraph")
    assert b5.views == b4.views
    assert b5.drop_ratio == b4.drop_ratio
    assert b5.subgraph_ratio == b4.subgraph_ratio
    assert b5.ratios == b4.ratios

    assert b6.names == b1.names
    assert b6.views == b1.views
    assert b6.drop_ratio == b1.drop_ratio
    assert b6.ratios == (0.1, 0.8)
    assert b6.subgraph_ratio == 0.8


def test_every_variant_has_its_own_folder(tmp_path):
    """Результаты вариантов не записываются в одну папку."""
    folders = [experiment_dir(tmp_path, name) for name in EXPERIMENTS]

    assert folders[0] == tmp_path / "base"
    assert folders[1] == tmp_path / "b1"
    assert len(set(folders)) == len(EXPERIMENTS)
