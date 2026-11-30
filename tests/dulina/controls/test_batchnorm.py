import torch

from dulina.controls.batchnorm import calibrate_batchnorm
from utils.method.model import GINEncoder


def changed_names(before: dict, after: dict) -> set[str]:
    """Названия параметров и буферов, значения которых изменились."""
    changed = {name for name, value in after.items() if not torch.equal(value, before[name])}
    return changed


def test_calibrate_batchnorm_keeps_original(toy_graphs):
    """Меняются только статистики копии, веса и оригинал остаются прежними."""
    encoder = GINEncoder(num_features=3, hidden_dim=8, num_layers=2)
    before = {name: value.clone() for name, value in encoder.state_dict().items()}

    calibrated = calibrate_batchnorm(encoder, toy_graphs, batch_size=16, device="cpu")
    changed_in_original = changed_names(before, encoder.state_dict())
    changed_in_copy = changed_names(before, calibrated.state_dict())

    # у BatchNorm меняются только накопленные среднее, дисперсия и счётчик батчей
    statistics = ("running_mean", "running_var", "num_batches_tracked")

    assert not changed_in_original
    assert changed_in_copy
    assert all(name.endswith(statistics) for name in changed_in_copy)
    assert not calibrated.training
