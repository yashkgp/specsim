"""specsim -- a configuration recommender for vLLM deployments.

The product is the recommendation, not the simulator. See README.md.
"""

from specsim.types import (
    DeployConfig,
    DeviceSpec,
    Estimate,
    Fidelity,
    ModelSpec,
    Provenance,
    SLO,
)

__version__ = "0.1.0.dev0"

REPLICATES_VLLM = "0.27.1"
"""The vLLM version whose scheduler and CLI surface this release replicates."""

__all__ = [
    "REPLICATES_VLLM",
    "SLO",
    "DeployConfig",
    "DeviceSpec",
    "Estimate",
    "Fidelity",
    "ModelSpec",
    "Provenance",
    "__version__",
]
