"""Shared plumbing for CF methods. A CF method plugs in by subclassing `CFMethod` (see cf/base.py).
"""
from robust_gcf.cf.base import CFMethod, load_method  # noqa: F401
from robust_gcf.cf.generate import generate_cfs, load_run, run_dir  # noqa: F401
