"""Pinned TRL adapter implementations."""

from .distillation import run_distillation
from .dpo import run_dpo
from .policy_optimization import run_grpo, run_sampo
from .sft import run_sft


def run_self_distillation(*args, **kwargs):  # noqa: ANN002, ANN003 - lazy: imports vLLM and the TRL fork
    from .self_distillation import run_self_distillation as run

    return run(*args, **kwargs)


__all__ = ["run_distillation", "run_dpo", "run_grpo", "run_sampo", "run_self_distillation", "run_sft"]
