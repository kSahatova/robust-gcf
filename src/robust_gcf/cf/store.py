"""How generated counterfactuals are stored on disk.

outputs/cfs/{dataset}/{target}/{inputs}/{method}/
    cfs.npy        float32 (N, C, R, R) in [0, 1], in evaluation-set order and resolution
    meta.parquet   one CFRecord per image (`extras` stored as a JSON string)
    config.json    method settings, input set, seed, n_images, validity; written last
                   (its presence marks finished CFs)

All CFs are made with M0. `inputs` is "clean" (the evaluation set) or the name of a perturbed copy.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from robust_gcf.core.paths import cfs_dir
from robust_gcf.core.schemas import CFRecord
from robust_gcf.core.task import TaskContext

CFS, META, CONFIG = "cfs.npy", "meta.parquet", "config.json"


def cf_dir(ctx: TaskContext, method_name: str, inputs: str = "clean") -> Path:
    return cfs_dir(ctx.outputs_root, ctx.dataset, ctx.name, inputs, method_name)


def is_finished(out_dir: Path) -> bool:
    return (out_dir / CONFIG).exists()


def save_cfs(out_dir: Path, cfs: np.ndarray, records: List[CFRecord], config: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / CONFIG).unlink(missing_ok=True)  # unfinished until config.json is rewritten
    np.save(out_dir / CFS, cfs)

    rows = [record.to_dict() for record in records]
    for row in rows:
        row["extras"] = json.dumps(row["extras"])  # parquet cannot store empty dicts
    pd.DataFrame(rows).to_parquet(out_dir / META, index=False)

    validity = float(np.mean([record.success for record in records]))
    config = {**config, "n_images": len(records), "validity": validity}
    (out_dir / CONFIG).write_text(json.dumps(config, indent=2), encoding="utf-8")


def load_cfs(out_dir: Path) -> Tuple[np.ndarray, pd.DataFrame, dict]:
    """(cfs, meta, config) as stored by `save_cfs`."""
    if not is_finished(out_dir):
        raise FileNotFoundError(f"no finished CFs at {out_dir} (missing {CONFIG})")
    config = json.loads((out_dir / CONFIG).read_text(encoding="utf-8"))
    return np.load(out_dir / CFS), pd.read_parquet(out_dir / META), config
