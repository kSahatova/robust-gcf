"""CSVLogger that survives resuming a training run.

  csv_logger    the logger for a run in `out`: logs/metrics.csv, continued when resuming from a checkpoint

Lightning's CSVLogger deletes an existing metrics.csv when it starts, so a resumed run loses the
metrics of the earlier one. With `resume_from`, the rows logged after the checkpoint's epoch are
dropped (the resumed run logs those epochs again) and the new rows are appended below the rest.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

import torch

try:
    from lightning.pytorch.loggers import CSVLogger
    from lightning.pytorch.loggers.csv_logs import ExperimentWriter
except ImportError:  # pragma: no cover
    from pytorch_lightning.loggers import CSVLogger
    from pytorch_lightning.loggers.csv_logs import ExperimentWriter


class AppendingWriter(ExperimentWriter):
    """Lightning's CSV writer, but it keeps an existing metrics.csv and appends to it."""

    def _check_log_dir_exists(self) -> None:  # Lightning's version deletes metrics.csv
        if self._fs.isfile(self.metrics_file_path):
            with open(self.metrics_file_path, newline="") as f:
                self.metrics_keys = sorted(csv.DictReader(f).fieldnames or [])


class AppendingCSVLogger(CSVLogger):
    """CSVLogger whose new rows go below the ones already in metrics.csv."""

    @property
    def experiment(self) -> AppendingWriter:
        if self._experiment is None:
            self._fs.makedirs(self.root_dir, exist_ok=True)
            self._experiment = AppendingWriter(log_dir=self.log_dir)
        return self._experiment


def trim_metrics(metrics_csv: Path, last_epoch: int) -> None:
    """Drop the rows logged after epoch `last_epoch` (0-based)."""
    if not metrics_csv.is_file():
        return
    with open(metrics_csv, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames, rows = reader.fieldnames, [row for row in reader if int(row["epoch"]) <= last_epoch]
    with open(metrics_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def csv_logger(out: Path, resume_from: Optional[Path] = None) -> CSVLogger:
    """The logger writing `out`/logs/metrics.csv; pass the checkpoint a run resumes from to continue it."""
    if resume_from is None:
        return CSVLogger(save_dir=str(out), name="logs", version="")
    last_epoch = torch.load(resume_from, map_location="cpu", weights_only=False, mmap=True)["epoch"]
    trim_metrics(Path(out) / "logs" / "metrics.csv", last_epoch)
    return AppendingCSVLogger(save_dir=str(out), name="logs", version="")
