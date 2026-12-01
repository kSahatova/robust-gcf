"""Shared plumbing for CF methods: task context, training data, evaluation set, generation.

    ctx = load_task("celeba_young")                       # target, M0, cache, threshold
    loaders = cf_dataloaders(ctx, balance=True)           # train a method's generator
    evalset = load_evalset(ctx)                           # the fixed factual instances
    out = generate_cfs(MyMethod(), ctx)                   # CFs + meta for every factual

A CF method plugs in by subclassing `CFMethod` (see cf/base.py).
"""
from robust_gcf.cf.base import CFMethod # noqa: F401
from robust_gcf.core.task import TaskContext, load_task  # noqa: F401
from robust_gcf.data.evalset import EvalSet, build_evalset, load_evalset  # noqa: F401
