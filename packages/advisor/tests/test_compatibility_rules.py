"""Compatibility, invariance and qualified-optimization rules on recorded snapshots."""

from typing import Any

from posttrain.advisor import compatibility, rule_findings
from posttrain.advisor.compatibility import backend_version, effective_backend_version


def _served(family: str, repo: str, *, mtp: bool | None = None) -> dict[str, Any]:
    facts: dict[str, Any] = {"family": family, "weight_precision": "bf16", "base": {"repo_id": repo, "revision": "r"}}
    if mtp is not None:
        facts["capabilities"] = {"mtp": mtp, "native_context_window": 32_768}
    return facts


def _seat(snap, engine: dict[str, Any], *, purpose=("eval",), backend="vllm@0.29.1.dev3", model=None) -> dict[str, Any]:  # noqa: ANN001
    seat = snap.rollout(engine, purpose=purpose, backend=backend)
    if model is not None:
        seat["resolved"]["model"] = model
    return seat


def _codes(snapshot: dict[str, Any]) -> dict[str, str]:
    return {issue.code: issue.severity for issue in rule_findings(snapshot)}


def test_backend_versions_order_dev_builds_before_releases() -> None:
    assert backend_version("vllm@0.29.1.dev3") == (0, 29, 1, 3)
    assert backend_version("vllm@0.25.1") < backend_version("vllm@0.29.1.dev3")  # type: ignore[operator]
    assert backend_version("vllm@62f6de733d7ae63b759329993bc209e67afdf431") is None
    assert backend_version("vllm@0.35.0") < backend_version("vllm@0.35.0.post1")  # type: ignore[operator]
    assert backend_version("vllm@0.35.0.post1+precompiled") == (0, 35, 0, 10_001)


def test_runtime_version_matches_the_packaged_vllm_fork() -> None:
    import tomllib
    from pathlib import Path

    serve = Path(__file__).resolve().parents[2] / "serve" / "pyproject.toml"
    packaged = tomllib.loads(serve.read_text())["tool"]["posttrain"]["vllm"]["version"]
    assert compatibility.RUNTIME_VLLM_LABEL == f"vllm@{packaged}"
    assert compatibility.RUNTIME_VLLM_VERSION == backend_version(compatibility.RUNTIME_VLLM_LABEL)


def test_stale_labels_are_checked_against_the_runtime_that_runs(snap) -> None:
    assert effective_backend_version("vllm@0.25.1") == compatibility.RUNTIME_VLLM_VERSION
    assert effective_backend_version("vllm@62f6de733d7ae63b759329993bc209e67afdf431") == (
        compatibility.RUNTIME_VLLM_VERSION
    )
    seat = _seat(
        snap,
        {"enable_prefix_caching": True, "max_num_seqs": 32, "batch_invariant": True},
        backend="vllm@0.25.1",
        model=_served("lfm2.5", "LiquidAI/LFM2.5-2.6B"),
    )
    codes = _codes({"environment": snap.environment(), "evaluation_inference": seat})
    assert codes["VLLM_BACKEND_LABEL_STALE"] == "info"
    assert "VLLM_HYBRID_CONTINUATION_REUSE_MISSING" not in codes
    assert "BATCH_INVARIANCE_UNTUNED_RUNTIME" not in codes
    current = _seat(snap, {"enable_prefix_caching": True}, backend=compatibility.RUNTIME_VLLM_LABEL)
    assert "VLLM_BACKEND_LABEL_STALE" not in _codes({"evaluation_inference": current})


def test_old_runtime_misses_hybrid_prefix_reuse_for_multi_turn_episodes(snap, monkeypatch) -> None:
    # Analyse the recorded labels as they ran (historical selections).
    monkeypatch.setattr(compatibility, "RUNTIME_VLLM_VERSION", None)
    lfm = _served("lfm2.5", "LiquidAI/LFM2.5-2.6B")
    seat = _seat(
        snap,
        {"enable_prefix_caching": True, "max_num_seqs": 32, "batch_invariant": True},
        backend="vllm@0.25.1",
        model=lfm,
    )
    codes = _codes({"environment": snap.environment(), "evaluation_inference": seat})
    assert codes["VLLM_HYBRID_CONTINUATION_REUSE_MISSING"] == "error"
    # Single-turn jobs (no environment) do not continue earlier turns.
    assert "VLLM_HYBRID_CONTINUATION_REUSE_MISSING" not in _codes({"evaluation_inference": seat})


def test_evaluations_without_batch_invariance_warn_and_invariance_needs_the_tuned_runtime(snap, monkeypatch) -> None:
    # Analyse the recorded labels as they ran (historical selections).
    monkeypatch.setattr(compatibility, "RUNTIME_VLLM_VERSION", None)
    base = {"enable_prefix_caching": True, "max_num_seqs": 20}
    assert _codes({"evaluation_inference": _seat(snap, base)})["BATCH_INVARIANCE_OFF_FOR_EVALUATION"] == "warning"
    invariant = {**base, "batch_invariant": True}
    assert "BATCH_INVARIANCE_OFF_FOR_EVALUATION" not in _codes({"evaluation_inference": _seat(snap, invariant)})
    assert (
        _codes({"evaluation_inference": _seat(snap, invariant, backend="vllm@0.25.1")})[
            "BATCH_INVARIANCE_UNTUNED_RUNTIME"
        ]
        == "error"
    )
    fa4 = _codes({"evaluation_inference": _seat(snap, {**invariant, "attention_backend_priority": ["SM120_FA4"]})})
    assert fa4["BATCH_INVARIANCE_WITH_SM120_FA4"] == "error"


def test_v035_fork_makes_sm120_fa4_invariant_and_recommends_it(snap, monkeypatch) -> None:
    # Analyse the recorded labels as they ran (historical selections).
    monkeypatch.setattr(compatibility, "RUNTIME_VLLM_VERSION", None)
    invariant = {"enable_prefix_caching": True, "max_num_seqs": 20, "batch_invariant": True}
    qwen = _served("qwen3.5", "Qwen/Qwen3.5-4B", mtp=True)
    fa4 = {**invariant, "attention_backend_priority": ["SM120_FA4"]}
    sm120 = {"execution_targets": snap.targets()}
    codes = _codes({**sm120, "evaluation_inference": _seat(snap, fa4, backend="vllm@0.35.0.dev1", model=qwen)})
    assert "BATCH_INVARIANCE_WITH_SM120_FA4" not in codes
    assert "BATCH_INVARIANCE_UNVALIDATED_ARCH" not in codes  # Qwen3.5 + prefix caching is validated
    assert "BATCH_INVARIANCE_ATTENTION_BACKEND" not in codes
    default = _codes({**sm120, "evaluation_inference": _seat(snap, invariant, backend="vllm@0.35.0.dev1", model=qwen)})
    assert default["BATCH_INVARIANCE_ATTENTION_BACKEND"] == "recommendation"
    old = _codes({"evaluation_inference": _seat(snap, invariant, model=qwen)})
    assert old["BATCH_INVARIANCE_UNVALIDATED_ARCH"] == "warning"


def test_models_with_qualified_drafters_warn_when_speculation_is_off(snap) -> None:
    gemma = _served("gemma4", "google/gemma-4-12B-it")
    engine = {"enable_prefix_caching": True, "batch_invariant": True}
    (issue,) = [
        issue
        for issue in rule_findings({"judge": _seat(snap, engine, purpose=("judge",), model=gemma)})
        if issue.code == "SPECULATIVE_DECODING_AVAILABLE"
    ]
    assert issue.severity == "warning" and "+40%" in issue.message and "gemma-4-12B-it-assistant" in (issue.hint or "")
    qwen = _served("qwen3.5", "Qwen/Qwen3.5-2B", mtp=True)
    assert (
        _codes({"judge": _seat(snap, engine, purpose=("judge",), model=qwen)})["SPECULATIVE_DECODING_AVAILABLE"]
        == "warning"
    )
    with_mtp = {**engine, "speculative_config": {"method": "mtp", "num_speculative_tokens": 2}}
    assert "SPECULATIVE_DECODING_AVAILABLE" not in _codes(
        {"judge": _seat(snap, with_mtp, purpose=("judge",), model=qwen)}
    )
    lfm = _served("lfm2.5", "LiquidAI/LFM2.5-2.6B", mtp=False)
    assert "SPECULATIVE_DECODING_AVAILABLE" not in _codes({"judge": _seat(snap, engine, purpose=("judge",), model=lfm)})


def test_attention_backend_rules(snap) -> None:
    gemma = _served("gemma4", "google/gemma-4-12B-it")
    engine = {
        "enable_prefix_caching": True,
        "batch_invariant": True,
        "speculative_config": {"method": "mtp"},
        "attention_backend_priority": ["SM120_FA4", "TRITON_ATTN"],
    }
    codes = _codes({"judge": _seat(snap, engine, purpose=("judge",), model=gemma)})
    assert codes["VLLM_SM120_FA4_ON_GEMMA"] == "error"
    assert codes["ATTENTION_BACKEND_PRIORITY_TRUNCATED"] == "warning"
    fa4 = {
        "enable_prefix_caching": True,
        "flash_attn_version": 4,
        "kv_cache_dtype": "turboquant_k8v4",
        "batch_invariant": True,
    }
    codes = _codes({"execution_targets": snap.targets(), "judge": _seat(snap, fa4, purpose=("judge",))})
    assert codes["VLLM_NATIVE_FA4_UNSUPPORTED_ON_SM120"] == "error"
    assert codes["VLLM_TURBOQUANT_FLASH_ATTN_INCOMPATIBLE"] == "error"


def test_trl_rollout_rules(snap) -> None:
    engine = {
        **snap.TUNED,
        "request_mode": "batch",
        "dtype": "bfloat16",
        "weight_sync_mode": "lora",
        "weight_name_prefix": "model.",
    }
    rollout = _seat(snap, engine, purpose=("rollout",), model=_served("lfm2.5", "LiquidAI/LFM2.5-2.6B"))
    training = snap.training(kind="qlora")
    training["resolved"]["backend_options"] = {
        "rollout_execution": {"env_workers": 5, "episodes_per_worker": 8, "worker_native_threads": 1},
        "vllm_policy_parity_max_mean_logp_delta": 0.2,
    }
    codes = _codes(
        {"training": training, "environment": snap.environment(max_concurrent=32), "rollout_inference": rollout}
    )
    assert codes["TRL_ROLLOUT_EXECUTION_INVALID"] == "error"
    # The colocated TRL rollout forwards dtype to vLLM, so an explicit dtype is no longer ignored.
    assert "TRL_ROLLOUT_DTYPE_NOT_APPLIED" not in codes
    assert codes["WEIGHT_NAME_PREFIX_FAMILY_MISMATCH"] == "error"
    assert codes["POLICY_PARITY_LIMIT_RELAXED"] == "warning"


def test_verl_overrides_are_reported(snap) -> None:
    training = snap.training()
    training["resolved"]["backend"] = "verl@0.6"
    rollout = _seat(snap, {}, purpose=("rollout",))
    codes = _codes({"training": training, "rollout_inference": rollout})
    assert codes["VERL_ROLLOUT_EAGER_BY_DEFAULT"] == "error"
    assert codes["VERL_PREFIX_CACHING_OFF_BY_DEFAULT"] == "warning"
    assert codes["VERL_ROLLOUT_SEQS_DEFAULT_TO_GROUP"] == "warning"
    # The worker honours an explicit choice, so only an omitted key is reported.
    explicit = _seat(snap, {"enable_prefix_caching": True}, purpose=("rollout",))
    assert "VERL_PREFIX_CACHING_OFF_BY_DEFAULT" not in _codes({"training": training, "rollout_inference": explicit})


def test_verl_hydra_overrides_that_shadow_selections_warn(snap) -> None:
    training = snap.training()
    training["resolved"]["backend"] = "verl@0.10.0.post1"
    training["resolved"]["backend_options"] = {
        "hydra_overrides": [
            "actor_rollout_ref.rollout.gpu_memory_utilization=0.55",
            "+actor_rollout_ref.rollout.enable_sleep_mode=true",
            "actor_rollout_ref.model.use_fused_kernels=true",
            "actor_rollout_ref.actor.strategy=fsdp2",
            "actor_rollout_ref.model.use_fused_kernels=false",
        ]
    }
    issues = [
        issue
        for issue in rule_findings({"training": training})
        if issue.code == "VERL_HYDRA_OVERRIDE_SHADOWS_SELECTION"
    ]
    assert [issue.severity for issue in issues] == ["warning"] * 3
    assert "gpu_memory_utilization" in issues[0].message and "fused kernels" in issues[2].message


def test_trl_no_op_options_warn(snap) -> None:
    training = snap.training()
    training["resolved"]["backend_options"] = {"logits_chunk_size": 128}
    assert _codes({"training": training})["TRL_OPTION_NO_OP"] == "warning"
    assert "TRL_OPTION_NO_OP" not in _codes({"training": snap.training()})


def test_acknowledged_compatibility_findings_become_information(snap) -> None:
    seat = _seat(snap, {"enable_prefix_caching": True, "max_num_seqs": 20})
    seat["resolved"]["performance_acknowledgements"] = {
        "BATCH_INVARIANCE_OFF_FOR_EVALUATION": "scores are compared only within one run"
    }
    assert _codes({"evaluation_inference": seat})["BATCH_INVARIANCE_OFF_FOR_EVALUATION"] == "info"


def test_float32_is_rejected_for_gated_deltanet_models(snap) -> None:
    qwen = _served("qwen3.5", "Qwen/Qwen3.5-0.8B")
    for dtype in ("float32", "float"):
        codes = _codes(
            {"rollout_inference": _seat(snap, {**snap.TUNED, "dtype": dtype}, purpose=("rollout",), model=qwen)}
        )
        assert codes["VLLM_FLOAT32_UNSUPPORTED_FOR_GATED_DELTANET"] == "error"
    # Float16 and bfloat16 run, and LFM2.5 (short convolutions, no Gated-DeltaNet) accepts float32.
    for dtype in ("float16", "bfloat16"):
        codes = _codes(
            {"rollout_inference": _seat(snap, {**snap.TUNED, "dtype": dtype}, purpose=("rollout",), model=qwen)}
        )
        assert "VLLM_FLOAT32_UNSUPPORTED_FOR_GATED_DELTANET" not in codes
    lfm = _served("lfm2.5", "LiquidAI/LFM2.5-1.2B-Thinking")
    codes = _codes(
        {"rollout_inference": _seat(snap, {**snap.TUNED, "dtype": "float32"}, purpose=("rollout",), model=lfm)}
    )
    assert "VLLM_FLOAT32_UNSUPPORTED_FOR_GATED_DELTANET" not in codes


def test_trl_training_precision_rules(snap) -> None:
    lfm = _served("lfm2.5", "LiquidAI/LFM2.5-1.2B-Thinking")
    training = snap.training()
    training["resolved"]["backend_options"] = {"training_precision": "fp16"}
    grpo = {"kind": "train.grpo"}

    def codes_for(engine: dict[str, Any], job: dict[str, str]) -> dict[str, str]:
        rollout = _seat(snap, {**snap.TUNED, **engine}, purpose=("rollout",), model=lfm)
        return _codes({"job_definition": job, "training": training, "rollout_inference": rollout})

    # An fp16 trainer with a bf16 (or checkpoint-dtype) sampler keeps the sampler's rounding.
    assert codes_for({}, grpo)["FP16_TRAINER_WITH_NON_FP16_ROLLOUT"] == "warning"
    assert codes_for({"dtype": "bfloat16"}, grpo)["FP16_TRAINER_WITH_NON_FP16_ROLLOUT"] == "warning"
    unified = codes_for({"dtype": "float16"}, grpo)
    assert "FP16_TRAINER_WITH_NON_FP16_ROLLOUT" not in unified
    assert "TRL_PRECISION_UNQUALIFIED_FOR_JOB" not in unified
    # Only online RL implements the precision options.
    assert codes_for({"dtype": "float16"}, {"kind": "train.sft"})["TRL_PRECISION_UNQUALIFIED_FOR_JOB"] == "error"
    training["resolved"]["backend_options"] = {"logits_float32": True}
    assert codes_for({}, {"kind": "train.dpo"})["TRL_PRECISION_UNQUALIFIED_FOR_JOB"] == "error"
    training["resolved"]["backend_options"] = {}
    assert "TRL_PRECISION_UNQUALIFIED_FOR_JOB" not in codes_for({}, {"kind": "train.sft"})


def test_float32_rejects_half_only_attention_and_lora_kernels(snap) -> None:
    lfm = _served("lfm2.5", "LiquidAI/LFM2.5-2.6B")

    def codes(engine: dict[str, Any]) -> dict[str, str]:
        return _codes({"rollout_inference": _seat(snap, {**snap.TUNED, **engine}, purpose=("rollout",), model=lfm)})

    assert codes({"dtype": "float32", "flash_attn_version": 2})["VLLM_FLOAT32_KERNEL_UNSUPPORTED"] == "error"
    assert (
        codes({"dtype": "float32", "attention_backend_priority": ["SM120_FA4"]})["VLLM_FLOAT32_KERNEL_UNSUPPORTED"]
        == "error"
    )
    assert codes({"dtype": "float32", "weight_sync_mode": "lora"})["VLLM_FLOAT32_KERNEL_UNSUPPORTED"] == "error"
    # A Triton-attention engine without LoRA can compute a float32 reference.
    assert "VLLM_FLOAT32_KERNEL_UNSUPPORTED" not in codes({"dtype": "float32"})
    assert "VLLM_FLOAT32_KERNEL_UNSUPPORTED" not in codes({"dtype": "bfloat16", "flash_attn_version": 2})


def test_float16_reports_bf16_only_kernels(snap) -> None:
    lfm = _served("lfm2.5", "LiquidAI/LFM2.5-2.6B")
    qwen = _served("qwen3.5", "Qwen/Qwen3.5-0.8B")
    invariant = {**snap.TUNED, "dtype": "float16", "batch_invariant": True, "max_num_seqs": 16}
    seat = _seat(snap, invariant, purpose=("rollout",), model=lfm)
    on_sm120 = _codes({"execution_targets": snap.targets(), "rollout_inference": seat})
    assert on_sm120["VLLM_FLOAT16_BF16_ONLY_KERNEL"] == "warning"
    # Without batch invariance LFM2.5 keeps every kernel it uses in bfloat16 or float16.
    plain = _seat(snap, {**snap.TUNED, "dtype": "float16"}, purpose=("rollout",), model=lfm)
    assert "VLLM_FLOAT16_BF16_ONLY_KERNEL" not in _codes(
        {"execution_targets": snap.targets(), "rollout_inference": plain}
    )
    gdn = _seat(snap, {**snap.TUNED, "dtype": "float16"}, purpose=("rollout",), model=qwen)
    assert _codes({"rollout_inference": gdn})["VLLM_FLOAT16_BF16_ONLY_KERNEL"] == "warning"
    bf16 = _seat(snap, {**invariant, "dtype": "bfloat16"}, purpose=("rollout",), model=qwen)
    assert "VLLM_FLOAT16_BF16_ONLY_KERNEL" not in _codes(
        {"execution_targets": snap.targets(), "rollout_inference": bf16}
    )


def test_verl_precision_rules(snap) -> None:
    lfm = _served("lfm2.5", "LiquidAI/LFM2.5-1.2B-Thinking")
    training = snap.training()
    training["resolved"]["backend"] = "verl@18338a0efbd6f103378d2861f4a078ad243db455"
    training["resolved"]["backend_options"] = {"training_precision": "fp16"}

    def codes_for(engine: dict[str, Any]) -> dict[str, str]:
        rollout = _seat(snap, {**engine}, purpose=("rollout",), model=lfm)
        return _codes({"job_definition": {"kind": "train.sampo"}, "training": training, "rollout_inference": rollout})

    # veRL passes bfloat16 unless the binding selects a dtype.
    assert codes_for({})["FP16_TRAINER_WITH_NON_FP16_ROLLOUT"] == "warning"
    assert "FP16_TRAINER_WITH_NON_FP16_ROLLOUT" not in codes_for({"dtype": "float16"})
    # The trainer options are not TRL-only any more.
    assert "TRL_PRECISION_UNQUALIFIED_FOR_JOB" not in codes_for({"dtype": "float16"})
    # A LoRA policy is synced through Punica, which rejects float32, whatever the engine keys say.
    assert codes_for({"dtype": "float32"})["VLLM_FLOAT32_KERNEL_UNSUPPORTED"] == "error"
