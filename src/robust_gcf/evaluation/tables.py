"""Results tables that several runs add to."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd


def update_csv(path: Path, new: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    """Write `new` into the CSV at `path`, replacing the rows whose `keys` values occur in `new`
    and keeping all others (e.g. other methods evaluated earlier). Returns the written table."""
    path = Path(path)
    if path.exists() and len(new):
        old = pd.read_csv(path)
        replaced = old.set_index(list(keys)).index.isin(new.set_index(list(keys)).index)
        new = pd.concat([old[~replaced], new], ignore_index=True)
    new = new.sort_values(list(keys), kind="stable").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new
