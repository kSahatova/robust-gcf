"""Cross-environment contracts. Imports only the stdlib and pydantic (no torch / tf / lightning).

Except `core.task` (TaskContext, load_task), which loads M0 and needs torch. It is not imported
here, so `import robust_gcf.core` stays torch-free; import it as `robust_gcf.core.task`.
"""
from robust_gcf.core.schemas import (  # noqa: F401
    AutoencoderMeta,
    CacheManifest,
    CFRecord,
    ClassifierMeta,
    EvalItem,
    PreprocessSpec,
    TargetSpec,
)
