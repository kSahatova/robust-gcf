"""Hydra composition of configs/: every task pulls in a consistent dataset + target."""
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from robust_gcf.core.schemas import TargetSpec
from robust_gcf.data.targets import load_target

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TASKS = sorted(p.stem for p in (CONFIGS / "task").glob("*.yaml"))


def _compose(overrides):
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        return compose("classifier", overrides=overrides)


def test_tasks_found():
    assert TASKS == ["celeba_smiling", "celeba_young", "chestmnist_effusion"]


@pytest.mark.parametrize("task", TASKS)
def test_task_composes(task):
    cfg = _compose([f"task={task}"])
    target = TargetSpec.from_dict(OmegaConf.to_container(cfg.target, resolve=True))
    assert target.name == task
    assert cfg.dataset.name == target.dataset          # task decides the dataset
    assert set(cfg) >= {"dataset", "target", "model", "paths", "seed"}
    assert "task" not in cfg                            # _global_: no extra nesting
    assert load_target(task) == target          # Hydra-free loader agrees


def test_default_task():
    cfg = _compose([])
    assert cfg.target.name == "celeba_smiling" and cfg.dataset.name == "celeba"
