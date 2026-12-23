"""Causal validation: interventions on states located by FPCL and FJC.

  - activation_patching_fjc: transfer states around FJC to a neutral prompt
  - fjc_injection:           FJC state injected downstream (Overprocessed)
  - fpcl_reinjection:        FPCL state injected near the output (Unresolved)
"""

from .base import CausalValidator, VALIDATOR_REGISTRY, get_validator
from .selectors import select_fjc_samples
from .activation_patching import ActivationPatchingFJC
from .injection import FJCInjection, FPCLReinjection

__all__ = [
    "CausalValidator",
    "VALIDATOR_REGISTRY",
    "get_validator",
    "select_fjc_samples",
    "ActivationPatchingFJC",
    "FJCInjection",
    "FPCLReinjection",
]
