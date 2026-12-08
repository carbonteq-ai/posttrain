"""Recovery-checkpoint discovery for the TRL self-distillation adapter (no TRL or vLLM imports)."""

from __future__ import annotations

from pathlib import Path

CHECKPOINT_PREFIX = "checkpoint-"
_REQUIRED_FILES = ("trainer_state.json", "optimizer.pt", "rng_state.pt")
_REQUIRED_ADAPTERS = ("student", "teacher")


def complete_checkpoints(output_dir: Path) -> list[Path]:
    """``checkpoint-N`` directories that hold the fork trainer's complete state, oldest first."""

    candidates = sorted(
        (
            path
            for path in output_dir.glob(f"{CHECKPOINT_PREFIX}*")
            if path.is_dir() and path.name.removeprefix(CHECKPOINT_PREFIX).isdigit()
        ),
        key=lambda path: int(path.name.removeprefix(CHECKPOINT_PREFIX)),
    )
    return [
        path
        for path in candidates
        if all((path / name).is_file() for name in _REQUIRED_FILES)
        and all((path / adapter / "adapter_model.safetensors").is_file() for adapter in _REQUIRED_ADAPTERS)
    ]


def latest_complete_checkpoint(output_dir: Path) -> Path | None:
    complete = complete_checkpoints(output_dir)
    return complete[-1] if complete else None


__all__ = ["CHECKPOINT_PREFIX", "complete_checkpoints", "latest_complete_checkpoint"]
