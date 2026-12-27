"""SlotGuard: metadata-only preflight checks for PyTorch optimizer state."""

from .compare import (
    VERDICT_AMBIGUOUS,
    VERDICT_SAFE,
    VERDICT_UNSAFE,
    compare_manifests,
    format_diagnostic,
    resolve_identities,
)
from .manifest import (
    SCHEMA_VERSION,
    SUPPORTED_OPTIMIZERS,
    ManifestError,
    load_manifest,
    state_keys_for,
    summarize_manifest,
    validate_manifest,
)
from .plan import build_repaired_state_dict, plan_repair

__version__ = "0.1.0"

__all__ = [
    "SCHEMA_VERSION",
    "SUPPORTED_OPTIMIZERS",
    "VERDICT_AMBIGUOUS",
    "VERDICT_SAFE",
    "VERDICT_UNSAFE",
    "ManifestError",
    "__version__",
    "build_repaired_state_dict",
    "compare_manifests",
    "format_diagnostic",
    "load_manifest",
    "plan_repair",
    "resolve_identities",
    "state_keys_for",
    "summarize_manifest",
    "validate_manifest",
]
