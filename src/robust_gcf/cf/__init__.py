"""Shared plumbing for CF methods. A CF method plugs in by subclassing `CFMethod` (see cf/base.py);
`generate_cfs` runs it and stores the CFs (cf/store.py), `evaluate_cfs` reads them back.
"""
from robust_gcf.cf.base import CFMethod, load_method  # noqa: F401
from robust_gcf.cf.evaluate import evaluate_cfs, summarize  # noqa: F401
from robust_gcf.cf.generate import generate_cfs  # noqa: F401
from robust_gcf.cf.store import cf_dir, is_finished, load_cfs  # noqa: F401
