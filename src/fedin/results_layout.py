from pathlib import Path


def experiment_dir(results_dir, name):
    return Path(results_dir) / name


def seed_dir(results_dir, name, dataset, seed):
    return experiment_dir(results_dir, name) / dataset / f'seed_{seed}'
