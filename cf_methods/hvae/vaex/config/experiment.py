"""Stand-in for upstream's config/experiment.py, which wraps drytorch and Hydra.

The vendored modules only call `Experiment.get_config()` while a model is built. Here the
config is any object with the fields they read, set for the duration of `Experiment.use_config`
(see cf_methods/hvae/model.py, `build_vaex`). This file is not from upstream.
"""
from __future__ import annotations

import contextlib
from typing import Any, Iterator, Generator

__all__ = ["Experiment"]


class Experiment:
    _config: Any = None

    @classmethod
    def get_config(cls) -> Any:
        if cls._config is None:
            raise RuntimeError("no VAEX config is set: build models with cf_methods.hvae.model.build_vaex")
        return cls._config

    @classmethod
    @contextlib.contextmanager
    def use_config(cls, config: Any) -> Generator[None]:
        previous, cls._config = cls._config, config
        try:
            yield
        finally:
            cls._config = previous
