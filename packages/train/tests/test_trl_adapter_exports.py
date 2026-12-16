"""The model view contains only reusable files. Recovery keeps all trainer state."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from posttrain.common import LocalArtifactRef, ProducedArtifact
from posttrain.common.variants import QWEN_35_2B
from posttrain.train import FullParameterUpdate, LoRAUpdate, QLoRAUpdate
from posttrain.train.backends.trl.common import (
    _project_checkpoint_model_view,
    finish_training,
    publish_checkpoint_views,
)

_MODEL = {
    "adapter_config.json": b"{}",
    "adapter_model.safetensors": b"trained weights",
    "tokenizer_config.json": b'{"pad_token":"<eos>"}',
    "tokenizer.json": b"tokenizer",
    "chat_template.jinja": b"template",
}
_TRAINING = {
    "trainer_state.json": b'{"global_step": 4}',
    "optimizer.pt": b"optimizer",
    "scheduler.pt": b"scheduler",
    "scaler.pt": b"scaler",
    "rng_state.pth": b"rng",
    "adaptive-curriculum-state.json": b"curriculum",
    "posttrain-reward-contract.json": b"reward",
    "posttrain-native-population.bin": b"native population",
    "training_args.bin": b"training arguments",
    "README.md": b"generated model card",
    "future-trainer-state.json": b"unknown recovery file",
}


def _write(path: Path, files: dict[str, bytes]) -> None:
    path.mkdir(exist_ok=True)
    for name, content in files.items():
        (path / name).write_bytes(content)


def _files(path: Path) -> dict[str, bytes]:
    return {item.name: item.read_bytes() for item in path.iterdir()}


@pytest.mark.parametrize("update", [LoRAUpdate(), QLoRAUpdate()])
@pytest.mark.parametrize("interrupted", [False, True])
def test_adapter_projection_preserves_complete_recovery_and_curriculum(
    tmp_path: Path, update: LoRAUpdate | QLoRAUpdate, interrupted: bool
) -> None:
    checkpoint = tmp_path / "checkpoint-4"
    _write(checkpoint, _MODEL | _TRAINING)
    artifacts: list[ProducedArtifact] = []
    context = SimpleNamespace(run_id="run", artifact=artifacts.append, event=lambda *_: None)
    publish_checkpoint_views(
        cast(Any, context),
        checkpoint,
        model=QWEN_35_2B,
        technique="grpo",
        settings=SimpleNamespace(id="test", revision="1"),
        update=update,
        workspace=tmp_path,
        interrupted=interrupted,
    )
    recovery, model, curriculum = artifacts
    assert _files(cast(LocalArtifactRef, recovery.reference).path) == _MODEL | _TRAINING
    assert _files(cast(LocalArtifactRef, model.reference).path) == _MODEL
    assert _files(cast(LocalArtifactRef, curriculum.reference).path) == {
        "adaptive-curriculum-state.json": b"curriculum"
    }


def test_projection_keeps_peft_shards_and_rejects_base_weights_before_replacing_model(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    destination = tmp_path / "model"
    sharded = {
        "adapter_config.json": b"{}",
        "adapter_model.safetensors.index.json": b"index",
        "adapter_model-00001-of-00002.safetensors": b"first",
        "adapter_model-00002-of-00002.safetensors": b"second",
    }
    _write(checkpoint, sharded | _TRAINING)
    assert _files(_project_checkpoint_model_view(checkpoint, destination)) == sharded
    _write(checkpoint, {"model.safetensors": b"base", "adapter_config.json": b"changed"})
    with pytest.raises(RuntimeError, match="full base-model weights"):
        _project_checkpoint_model_view(checkpoint, destination)
    assert _files(destination) == sharded


@pytest.mark.parametrize("update", [LoRAUpdate(), QLoRAUpdate(), FullParameterUpdate()])
def test_terminal_export_preserves_tokenizer_and_full_tune_behavior(
    tmp_path: Path, update: LoRAUpdate | QLoRAUpdate | FullParameterUpdate
) -> None:
    checkpoint = tmp_path / "checkpoint-4"
    _write(checkpoint, _MODEL | _TRAINING)
    full = isinstance(update, FullParameterUpdate)
    exported = {"model.safetensors": b"weights"} if full else _MODEL
    extras = {"training_args.bin": b"arguments", "README.md": b"generated model card"}
    tokenizer = {"tokenizer.json": b"final tokenizer", "custom-vocab.txt": b"custom vocabulary"}
    trainer = SimpleNamespace(
        args=SimpleNamespace(output_dir=str(tmp_path)),
        state=SimpleNamespace(global_step=4, log_history=[]),
        save_model=lambda target: _write(target, exported | extras),
    )
    result = finish_training(
        cast(Any, SimpleNamespace()),
        trainer,
        SimpleNamespace(
            metrics={"train_loss": 1, "train_runtime": 2, "train_samples_per_second": 3, "train_steps_per_second": 4}
        ),
        SimpleNamespace(save_pretrained=lambda target: _write(target, tokenizer)),
        tmp_path,
        "sft",
        update,
        {
            "get_last_checkpoint": lambda _: str(checkpoint),
            "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
        },
    )
    assert result.model_dir == tmp_path / ("weights" if full else "adapter")
    assert _files(result.model_dir) == exported | tokenizer | (extras if full else {})
    assert result.recovery_checkpoint == checkpoint
    assert _files(checkpoint) == _MODEL | _TRAINING
