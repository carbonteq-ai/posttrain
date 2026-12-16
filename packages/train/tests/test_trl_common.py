"""Focused tests for family-aware TRL model loading."""

import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest
from posttrain.common import JsonValue, LocalArtifactRef, ProducedArtifact
from posttrain.common.variants import GEMMA_4_12B_IT, K2_HORIZON_7B, QWEN_35_2B
from posttrain.train import LoRAUpdate, TrainingLoop
from posttrain.train.backends.trl.common import (
    checkpoint_callback_type,
    load_tokenizer,
    load_trainable_model,
    preserve_recovery_checkpoint_after_error,
    publish_interrupted_recovery_checkpoint,
    vllm_rollout_options,
)
from posttrain.train.backends.trl.policy_config import _configure_torch_compile


def test_runtime_observation_does_not_require_unused_quantization_package(monkeypatch):
    from importlib.metadata import PackageNotFoundError

    from posttrain.train.backends.trl.common import emit_runtime_versions

    def version(name):
        if name == "bitsandbytes":
            raise PackageNotFoundError(name)
        return "test-version"

    events = []
    monkeypatch.setattr("posttrain.train.backends.trl.common.version", version)
    emit_runtime_versions(
        cast(Any, SimpleNamespace(event=lambda name, fields: events.append((name, fields)))),
        {"torch": SimpleNamespace(version=SimpleNamespace(cuda="13.0"))},
    )
    assert events[0][1]["bitsandbytes"] is None
    assert events[0][1]["trl"] == "test-version"


@dataclass
class CaptureContext:
    run_id: str = "run/example"
    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    artifacts: list[ProducedArtifact] = field(default_factory=list)

    def event(self, name: str, attributes: dict[str, Any]) -> None:
        self.events.append((name, attributes))

    def artifact(self, artifact: ProducedArtifact) -> None:
        self.artifacts.append(artifact)


def _write_lora_recovery_checkpoint(path: Path) -> None:
    path.mkdir()
    for name in (
        "adapter_config.json",
        "adapter_model.safetensors",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
    ):
        (path / name).write_bytes(name.encode())
    (path / "trainer_state.json").write_text('{"global_step": 4}\n', encoding="utf-8")


def test_causal_lm_auto_class_keeps_each_family_on_its_trained_class() -> None:
    pytest.importorskip("transformers")
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    # Training loads every family through AutoModelForCausalLM: Gemma 4 (E2B, E4B and 31B are `gemma4`, 12B is
    # `gemma4_unified`) must stay on its multimodal class, Qwen3.5 on its text-only class and LFM2.5 on its causal LM.
    assert MODEL_FOR_CAUSAL_LM_MAPPING_NAMES["gemma4"] == "Gemma4ForConditionalGeneration"
    assert MODEL_FOR_CAUSAL_LM_MAPPING_NAMES["gemma4_unified"] == "Gemma4UnifiedForConditionalGeneration"
    assert MODEL_FOR_CAUSAL_LM_MAPPING_NAMES["qwen3_5"] == "Qwen3_5ForCausalLM"
    assert MODEL_FOR_CAUSAL_LM_MAPPING_NAMES["lfm2"] == "Lfm2ForCausalLM"


def test_gemma4_checkpoint_loads_identically_through_causal_and_multimodal_auto_classes(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.Gemma4Config(
        text_config={
            "vocab_size": 99,
            "hidden_size": 32,
            "intermediate_size": 37,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window": 16,
            "vocab_size_per_layer_input": 99,
            "hidden_size_per_layer_input": 16,
            "num_kv_shared_layers": 0,
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "patch_size": 5,
            "position_embedding_size": 128,
        },
        audio_config=None,
    )
    torch.manual_seed(0)
    transformers.Gemma4ForConditionalGeneration(config).save_pretrained(tmp_path)

    # The loader used AutoModelForMultimodalLM for Gemma 4; AutoModelForCausalLM must build the same model.
    causal, causal_info = transformers.AutoModelForCausalLM.from_pretrained(tmp_path, output_loading_info=True)
    multimodal = transformers.AutoModelForMultimodalLM.from_pretrained(tmp_path)
    assert type(causal) is type(multimodal) is transformers.Gemma4ForConditionalGeneration
    assert not causal_info["missing_keys"] and not causal_info["unexpected_keys"]
    causal_state, multimodal_state = causal.state_dict(), multimodal.state_dict()
    assert causal_state.keys() == multimodal_state.keys()
    assert all(torch.equal(causal_state[name], multimodal_state[name]) for name in causal_state)
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        assert torch.equal(causal(input_ids=ids).logits, multimodal(input_ids=ids).logits)


def test_trainable_model_loader_honors_requested_dtype() -> None:
    calls: list[dict[str, object]] = []

    class Factory:
        @staticmethod
        def from_pretrained(_repo: str, **kwargs: object) -> Any:
            calls.append(kwargs)
            return SimpleNamespace(config=SimpleNamespace(use_cache=True))

    imports = {
        "torch": SimpleNamespace(bfloat16="bf16", float32="fp32"),
        "AutoModelForCausalLM": Factory,
        "get_peft_model": lambda model, _config: model,
        "LoraConfig": lambda **_kwargs: object(),
    }
    loop = SimpleNamespace(gradient_checkpointing=False)

    model = load_trainable_model(
        QWEN_35_2B,
        LoRAUpdate(),
        cast(TrainingLoop, loop),
        imports,
        model_dtype="float32",
    )

    assert model.config.use_cache is False
    assert calls == [
        {
            "revision": QWEN_35_2B.base.revision,
            "device_map": {"": 0},
            "dtype": "fp32",
            "attn_implementation": "sdpa",
            "trust_remote_code": False,
        }
    ]
    with pytest.raises(ValueError, match="bfloat16.*float32"):
        load_trainable_model(QWEN_35_2B, LoRAUpdate(), cast(TrainingLoop, loop), imports, model_dtype="float64")


def test_trainable_model_loader_expands_explicit_lora_target_module_csv() -> None:
    lora_configs: list[dict[str, object]] = []

    class Factory:
        @staticmethod
        def from_pretrained(_repo: str, **_kwargs: object) -> Any:
            return SimpleNamespace(config=SimpleNamespace(use_cache=True))

    imports = {
        "torch": SimpleNamespace(bfloat16="bf16", float32="fp32"),
        "AutoModelForCausalLM": Factory,
        "get_peft_model": lambda model, _config: model,
        "LoraConfig": lambda **kwargs: lora_configs.append(kwargs) or object(),
    }

    load_trainable_model(
        K2_HORIZON_7B,
        LoRAUpdate(target_modules="q_proj, v_proj"),
        cast(TrainingLoop, SimpleNamespace(gradient_checkpointing=False)),
        imports,
        model_dtype="bfloat16",
    )

    assert lora_configs[0]["target_modules"] == ["q_proj", "v_proj"]


def test_k2_tokenizer_enables_only_its_pinned_remote_code() -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    class Factory:
        @staticmethod
        def from_pretrained(repo: str, **kwargs: object) -> Any:
            calls.append((repo, kwargs))
            return SimpleNamespace(pad_token_id=0, padding_side="left")

    load_tokenizer(K2_HORIZON_7B, {"AutoTokenizer": Factory})

    assert calls == [
        (
            "IFM/K2-Horizon-7B",
            {
                "revision": "586b03f0fd1fbbf2f13eeafc33749e95ae34dd10",
                "trust_remote_code": True,
            },
        )
    ]


def test_gemma_mtp_materializes_the_pinned_assistant_before_trl(monkeypatch) -> None:
    calls: list[tuple[str, str]] = []
    hub = ModuleType("huggingface_hub")

    def snapshot_download(*, repo_id: str, revision: str) -> str:
        calls.append((repo_id, revision))
        return "/var/lib/posttrain/cache/huggingface/models--gemma-assistant/snapshots/pinned"

    hub.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    speculative, kwargs = vllm_rollout_options(
        GEMMA_4_12B_IT,
        {
            "mode": "colocate",
            "speculative_config": {
                "method": "mtp",
                "num_speculative_tokens": 1,
                "assistant_model": "google/gemma-4-12B-it-assistant",
                "assistant_revision": "364bd03c9952e5b7da73665ee30c9eccfc408345",
            },
        },
    )
    assert speculative == {
        "method": "mtp",
        "num_speculative_tokens": 1,
        "model": "/var/lib/posttrain/cache/huggingface/models--gemma-assistant/snapshots/pinned",
    }
    assert kwargs == {"revision": GEMMA_4_12B_IT.base.revision, "disable_log_stats": False}
    assert calls == [("google/gemma-4-12B-it-assistant", "364bd03c9952e5b7da73665ee30c9eccfc408345")]


def test_gemma_mtp_rejects_an_unpinned_or_incomplete_assistant() -> None:
    with pytest.raises(ValueError, match="assistant_model and assistant_revision"):
        vllm_rollout_options(
            GEMMA_4_12B_IT,
            {"mode": "colocate", "speculative_config": {"method": "mtp", "num_speculative_tokens": 1}},
        )
    with pytest.raises(ValueError, match="full 40-character commit SHA"):
        vllm_rollout_options(
            GEMMA_4_12B_IT,
            {
                "mode": "colocate",
                "speculative_config": {
                    "method": "mtp",
                    "num_speculative_tokens": 1,
                    "assistant_model": "google/gemma-4-12B-it-assistant",
                    "assistant_revision": "main",
                },
            },
        )


@pytest.mark.parametrize("stale_main", [False, True])
def test_colocated_rollout_resolves_pinned_base_offline(tmp_path: Path, stale_main: bool) -> None:
    hub = pytest.importorskip("huggingface_hub")
    policy = replace(
        QWEN_35_2B,
        form="peft-adapter",
        artifact=LocalArtifactRef(tmp_path / "adapter", "1" * 64),
        revision="adapter-v2",
    )
    base = policy.base
    repo = tmp_path / f"models--{base.repo_id.replace('/', '--')}"
    pinned = repo / "snapshots" / base.revision
    pinned.mkdir(parents=True)
    (pinned / "model.safetensors").touch()
    main = repo / "refs" / "main"
    if stale_main:
        main.parent.mkdir()
        main.write_text("0" * 40)
        (repo / "snapshots" / main.read_text()).mkdir()

    _, kwargs = vllm_rollout_options(policy, {"mode": "colocate", "request_mode": "async"})
    snapshot = hub.snapshot_download(
        repo_id=base.repo_id,
        revision=(kwargs or {}).get("revision"),
        allow_patterns="*.safetensors",
        cache_dir=tmp_path,
        local_files_only=True,
    )
    assert Path(snapshot) == pinned
    assert (main.read_text() if main.exists() else None) == ("0" * 40 if stale_main else None)


def test_server_rollout_leaves_model_loading_to_the_server() -> None:
    assert vllm_rollout_options(QWEN_35_2B, {"mode": "server"}) == (None, None)


def test_vllm_rollout_options_preserves_bounded_large_batch_wave_settings() -> None:
    speculative, kwargs = vllm_rollout_options(
        QWEN_35_2B,
        {
            "mode": "colocate",
            "max_num_seqs": 32,
            "max_num_batched_tokens": 32768,
        },
    )

    assert speculative is None
    assert kwargs == {"revision": QWEN_35_2B.base.revision, "max_num_seqs": 32, "max_num_batched_tokens": 32768}


def test_vllm_rollout_options_preserves_attention_cache_and_scheduler_settings() -> None:
    speculative, kwargs = vllm_rollout_options(
        QWEN_35_2B,
        {
            "mode": "colocate",
            "flash_attn_version": 4,
            "enable_chunked_prefill": True,
            "enable_prefix_caching": True,
            "kv_cache_memory_bytes": 512 * 1024 * 1024,
        },
    )

    assert speculative is None
    assert kwargs == {
        "revision": QWEN_35_2B.base.revision,
        "kv_cache_memory_bytes": 512 * 1024 * 1024,
        "enable_chunked_prefill": True,
        "enable_prefix_caching": True,
        "attention_config": {"flash_attn_version": 4},
    }


def test_vllm_rollout_options_forwards_attention_backend_priority() -> None:
    speculative, kwargs = vllm_rollout_options(
        QWEN_35_2B,
        {
            "flash_attn_version": 4,
            "attention_backend_priority": [
                "B12X",
                "FLASH_ATTN",
                "FLASHINFER",
                "TRITON_ATTN",
            ],
        },
    )

    assert speculative is None
    assert kwargs == {
        "revision": QWEN_35_2B.base.revision,
        "attention_config": {
            "flash_attn_version": 4,
            "backend": "B12X",
        },
    }


@pytest.mark.parametrize(
    ("priority", "match"),
    [
        ("B12X", "list or tuple"),
        ([], "must not be empty"),
        (["b12x"], "uppercase backend names"),
        (["B12X", "B12X"], "must not contain duplicates"),
    ],
)
def test_vllm_rollout_options_rejects_invalid_backend_priority(priority: JsonValue, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        vllm_rollout_options(QWEN_35_2B, {"attention_backend_priority": priority})


def test_vllm_rollout_options_rejects_invalid_attention_version_syntax() -> None:
    with pytest.raises(ValueError, match="one of 2, 3, or 4"):
        vllm_rollout_options(QWEN_35_2B, {"flash_attn_version": 5})


def test_vllm_rollout_options_defers_attention_cache_compatibility_to_backend() -> None:
    speculative, kwargs = vllm_rollout_options(
        QWEN_35_2B,
        {"flash_attn_version": 4, "kv_cache_dtype": "turboquant_k8v4"},
    )

    assert speculative is None
    assert kwargs == {
        "revision": QWEN_35_2B.base.revision,
        "attention_config": {"flash_attn_version": 4},
        "kv_cache_dtype": "turboquant_k8v4",
        "dtype": "float16",
    }


def test_mtp_compile_disable_is_applied_before_runtime_import(monkeypatch) -> None:
    monkeypatch.delenv("TORCH_COMPILE_DISABLE", raising=False)
    _configure_torch_compile({"disable_torch_compile": True})
    assert __import__("os").environ["TORCH_COMPILE_DISABLE"] == "1"


def test_mtp_compile_disable_requires_a_boolean() -> None:
    with pytest.raises(ValueError, match="disable_torch_compile must be a boolean"):
        _configure_torch_compile({"disable_torch_compile": "yes"})


def test_interrupted_lora_run_publishes_recovery_and_model_views(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint-4"
    _write_lora_recovery_checkpoint(checkpoint)
    context = CaptureContext()
    trainer = SimpleNamespace(
        args=SimpleNamespace(output_dir=str(tmp_path)),
        state=SimpleNamespace(global_step=5),
    )

    retained = publish_interrupted_recovery_checkpoint(
        context,  # type: ignore[arg-type]
        trainer,
        technique="sft",
        model=QWEN_35_2B,
        settings=SimpleNamespace(id="training-settings/test", revision="1"),
        update=LoRAUpdate(),
        imports={"get_last_checkpoint": lambda _: str(checkpoint)},
    )

    assert retained == checkpoint
    assert len(context.artifacts) == 2
    recovery, model = context.artifacts
    assert recovery.kind == "training-checkpoint"
    assert recovery.role == "recovery"
    assert recovery.reference.path == checkpoint.resolve()  # type: ignore[union-attr]
    assert recovery.metadata["global_step"] == 4
    assert model.kind == "model-adapter"
    assert model.role == "checkpoint-model"
    assert model.metadata["checkpoint_snapshot_id"] == "run/example/step-00000004"
    assert model.reference.path.is_dir()  # type: ignore[union-attr]
    assert not tuple(checkpoint.glob("model*.safetensors"))
    assert context.events[-1][0] == "checkpoint_saved"
    assert context.events[-1][1]["global_step"] == 4


def test_checkpoint_callback_publishes_paired_views_on_save(tmp_path: Path) -> None:
    checkpoint = tmp_path / "trainer" / "checkpoint-4"
    checkpoint.parent.mkdir()
    _write_lora_recovery_checkpoint(checkpoint)

    class TrainerCallback:
        pass

    context = CaptureContext()
    state_writes: list[Path] = []

    def write_controller_state(path: Path) -> None:
        state_writes.append(path)
        (path / "adaptive-curriculum-state.json").write_text("{}\n", encoding="utf-8")

    callback = checkpoint_callback_type(
        context,  # type: ignore[arg-type]
        {
            "TrainerCallback": TrainerCallback,
            "get_last_checkpoint": lambda _: str(checkpoint),
        },
        model=QWEN_35_2B,
        technique="grpo",
        settings=SimpleNamespace(id="training-settings/test", revision="1"),
        update=LoRAUpdate(),
        workspace=tmp_path,
        checkpoint_state_writer=write_controller_state,
    )()

    result = callback.on_save(
        SimpleNamespace(output_dir=str(tmp_path / "trainer")),
        SimpleNamespace(global_step=4),
        "control",
    )

    assert result == "control"
    # The controller wrote its snapshot into the checkpoint, so the save also publishes the
    # curriculum view on the same cadence as the recovery and model views.
    assert [artifact.kind for artifact in context.artifacts] == [
        "training-checkpoint",
        "model-adapter",
        "adaptive-curriculum-state",
    ]
    assert context.artifacts[2].metadata["checkpoint_view"] == "curriculum"
    assert state_writes == [checkpoint.resolve()]
    assert (checkpoint / "adaptive-curriculum-state.json").is_file()
    model_path = context.artifacts[1].reference.path  # type: ignore[union-attr]
    assert model_path == (tmp_path / "checkpoints" / "step-00000004" / "model").resolve()
    assert (model_path / "adapter_model.safetensors").is_file()
    assert not (model_path / "optimizer.pt").exists()


def test_interrupted_run_without_a_complete_checkpoint_is_not_published(tmp_path: Path) -> None:
    context = CaptureContext()
    trainer = SimpleNamespace(
        args=SimpleNamespace(output_dir=str(tmp_path)),
        state=SimpleNamespace(global_step=0),
    )

    retained = publish_interrupted_recovery_checkpoint(
        context,  # type: ignore[arg-type]
        trainer,
        technique="dpo",
        model=QWEN_35_2B,
        settings=SimpleNamespace(id="training-settings/test", revision="1"),
        update=LoRAUpdate(),
        imports={"get_last_checkpoint": lambda _: None},
    )

    assert retained is None
    assert context.artifacts == []
    assert context.events == [("recovery_checkpoint_unavailable", {"technique": "dpo"})]


def test_recovery_publication_failure_does_not_replace_training_error(tmp_path: Path) -> None:
    context = CaptureContext()
    trainer = SimpleNamespace(
        args=SimpleNamespace(output_dir=str(tmp_path)),
        state=SimpleNamespace(global_step=1),
    )
    error = RuntimeError("training failed")

    preserve_recovery_checkpoint_after_error(
        context,  # type: ignore[arg-type]
        trainer,
        error,
        technique="grpo",
        model=QWEN_35_2B,
        settings=SimpleNamespace(id="training-settings/test", revision="1"),
        update=LoRAUpdate(),
        imports={"get_last_checkpoint": lambda _: str(tmp_path / "missing")},
    )

    assert str(error) == "training failed"
    assert len(error.__notes__) == 1
    assert error.__notes__[0].startswith("failed to retain the latest recovery checkpoint: FileNotFoundError(")
    assert "missing" in error.__notes__[0]


DSPARK = {
    "method": "dspark",
    "model": "LiquidAI/LFM2.5-2.6B-DSpark",
    "revision": "458cedab07d0f7b2b05700c77e1aa463d43d6f04",
    "num_speculative_tokens": 9,
}


def test_dspark_rollout_passes_the_pinned_drafter_to_vllm() -> None:
    speculative, kwargs = vllm_rollout_options(
        QWEN_35_2B, {"speculative_config": DSPARK, "kv_cache_memory_bytes": 6979321856}
    )

    assert speculative == DSPARK
    assert kwargs == {
        "revision": QWEN_35_2B.base.revision,
        "kv_cache_memory_bytes": 6979321856,
        "disable_log_stats": False,
    }


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"revision": "main"}, "40-character commit SHA"),
        ({"model": "LFM2.5-2.6B-DSpark"}, "owner/repository"),
    ],
)
def test_dspark_rollout_rejects_an_unpinned_drafter(override: dict[str, JsonValue], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        vllm_rollout_options(QWEN_35_2B, {"speculative_config": {**DSPARK, **override}})


DFLASH = {
    "method": "dflash",
    "model": "z-lab/Qwen3.5-4B-DFlash",
    "revision": "9a1996ccf887b79ab3af4fcbf8c1d1f4b5658bcf",
    "num_speculative_tokens": 7,
}


def test_dflash_rollout_passes_the_pinned_drafter_to_vllm() -> None:
    speculative, kwargs = vllm_rollout_options(QWEN_35_2B, {"speculative_config": DFLASH})

    assert speculative == DFLASH
    assert kwargs == {"revision": QWEN_35_2B.base.revision, "disable_log_stats": False}


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"revision": "main"}, "TRL DFlash speculative revision must be a full 40-character commit SHA"),
        ({"model": "Qwen3.5-4B-DFlash"}, "TRL DFlash speculative rollout requires model as an owner/repository"),
    ],
)
def test_dflash_rollout_rejects_an_unpinned_drafter(override: dict[str, JsonValue], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        vllm_rollout_options(QWEN_35_2B, {"speculative_config": {**DFLASH, **override}})


def test_rollout_rejects_an_unknown_speculative_method() -> None:
    with pytest.raises(ValueError, match="only native MTP, DSpark or DFlash"):
        vllm_rollout_options(QWEN_35_2B, {"speculative_config": {"method": "eagle", "num_speculative_tokens": 2}})
