import torch

from robust_gcf.training.csv_logger import csv_logger


def test_resumed_run_appends_to_metrics_csv(tmp_path):
    metrics = tmp_path / "logs" / "metrics.csv"
    metrics.parent.mkdir()
    metrics.write_text("epoch,step,train/g_loss\n0,9,1.0\n1,19,0.5\n")
    checkpoint = tmp_path / "last.ckpt"
    torch.save({"epoch": 0}, checkpoint)  # saved after epoch 0, so epoch 1 is logged again

    logger = csv_logger(tmp_path, resume_from=checkpoint)
    logger.log_metrics({"epoch": 1, "val/g_loss": 0.7}, step=19)
    logger.save()

    rows = metrics.read_text().splitlines()
    assert rows == ["epoch,step,train/g_loss,val/g_loss", "0,9,1.0,", "1,19,,0.7"]


def test_fresh_run_replaces_metrics_csv(tmp_path):
    metrics = tmp_path / "logs" / "metrics.csv"
    metrics.parent.mkdir()
    metrics.write_text("epoch,step,train/g_loss\n0,9,1.0\n")

    logger = csv_logger(tmp_path)
    logger.log_metrics({"epoch": 0, "train/g_loss": 2.0}, step=9)
    logger.save()

    assert metrics.read_text().splitlines() == ["epoch,step,train/g_loss", "0,9,2.0"]
