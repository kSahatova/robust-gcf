import pytest

from robust_gcf.training.utils import check_resume_settings

SETTINGS = {"balanced": True, "batch_size": 16, "epochs": 20, "train": {"lr": 2e-4}}


def test_resume_with_the_same_settings_runs(tmp_path):
    check_resume_settings(tmp_path, SETTINGS, resuming=False)
    check_resume_settings(tmp_path, SETTINGS, resuming=True)


def test_resume_with_other_settings_is_refused(tmp_path):
    check_resume_settings(tmp_path, SETTINGS, resuming=False)
    changed = {**SETTINGS, "balanced": False, "train": {"lr": 1e-4}}
    with pytest.raises(ValueError, match="balanced: True -> False") as error:
        check_resume_settings(tmp_path, changed, resuming=True)
    assert "train.lr" in str(error.value)


def test_ignored_settings_may_change(tmp_path):
    check_resume_settings(tmp_path, SETTINGS, resuming=False)
    check_resume_settings(tmp_path, {**SETTINGS, "epochs": 30, "train": {"lr": 1e-4}}, resuming=True,
                          ignore=("epochs", "train"))


def test_a_fresh_run_replaces_the_settings(tmp_path):
    check_resume_settings(tmp_path, SETTINGS, resuming=False)
    check_resume_settings(tmp_path, {**SETTINGS, "balanced": False}, resuming=False)
    check_resume_settings(tmp_path, {**SETTINGS, "balanced": False}, resuming=True)
