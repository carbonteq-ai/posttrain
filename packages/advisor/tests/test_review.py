"""The review runs the rules and the calculator on a recorded snapshot."""

from typing import Any

from posttrain.advisor import Architecture, review

LFM = Architecture(
    parameters=2_600_000_000,
    hidden_size=2_048,
    layers=30,
    attention_layers=8,
    kv_heads=8,
    head_dim=64,
    recurrent_layers=22,
    max_position_embeddings=32_768,
)


def _load(repo_id: str, revision: str | None) -> Architecture:
    assert (repo_id, revision) == ("LiquidAI/LFM2.5-2.6B", "abc")
    return LFM


def _snapshot(snap, engine, **settings):  # noqa: ANN001, ANN003, ANN202
    return {
        "model": snap.model(),
        "training": snap.training(),
        "settings": snap.settings(**settings),
        "environment": snap.environment(),
        "rollout_inference": snap.rollout(engine),
        "execution_targets": snap.targets(),
    }


def test_rules_need_no_model_config(snap) -> None:
    result = review(_snapshot(snap, {**snap.TUNED, "enforce_eager": True, "request_mode": "async"}))
    # The fixture binding records vLLM 0.29.1.dev3; jobs now run the packaged fork.
    assert [issue.code for issue in result.findings] == ["VLLM_EAGER_DISABLES_CUDA_GRAPHS", "VLLM_BACKEND_LABEL_STALE"]
    assert result.recommendations == {}


def test_calculator_recommends_engine_settings_and_step_options(snap) -> None:
    engine = {**snap.TUNED, "max_num_seqs": 40, "max_num_batched_tokens": 16_384, "gpu_memory_utilization": 0.14}
    result = review(_snapshot(snap, engine), _load)
    recommendation: Any = result.recommendations["rollout_inference"]
    rows = {row["key"]: row for row in recommendation["settings"]}
    assert rows["max_num_seqs"]["suggested"] == 40 and rows["max_num_seqs"]["changed"] is False
    step = recommendation["step"]
    assert step["step_sequences"] == 40 and step["waves"] == 1
    labels = [option["label"] for option in step["options"]]
    assert labels[:2] == ["current", "recommended"]
    recommended = step["options"][1]
    # Oversampling takes at most 20% of the recommended step; the rest is prompts.
    assert recommended["oversample_groups"] * 4 <= 0.2 * recommended["rows"]
    assert recommended["relative_step_time"] > 1 and recommended["relative_rows_per_second"] > 1
    codes = {issue.code for issue in result.findings}
    assert "CALCULATOR_STEP_BELOW_USEFUL_CONCURRENCY" in codes
    step_issue = next(issue for issue in result.findings if issue.code == "CALCULATOR_STEP_BELOW_USEFUL_CONCURRENCY")
    assert step_issue.path == "settings.num_prompts_per_step"


def test_shortfalls_are_warnings(snap) -> None:
    engine = {**snap.TUNED, "max_num_seqs": 16, "max_num_batched_tokens": 8_192, "kv_cache_memory_bytes": 1 << 30}
    codes = {issue.code: issue.severity for issue in review(_snapshot(snap, engine), _load).findings}
    assert codes["CALCULATOR_MAX_NUM_SEQS_BELOW_CONCURRENCY"] == "warning"
    assert codes["CALCULATOR_BATCHED_TOKENS_BELOW_RECOMMENDED"] == "warning"
    assert codes["CALCULATOR_KV_CACHE_BELOW_CONCURRENCY"] == "warning"


def test_a_step_larger_than_fits_is_collected_in_waves(snap) -> None:
    snapshot = _snapshot(snap, dict(snap.TUNED), prompts=64, prompt=3_072, completion=1_024)
    snapshot["execution_targets"] = snap.targets(memory_gb=8.0, accelerator="RTX3070TI")
    snapshot["rollout_inference"]["resolved"]["engine"] = {**snap.TUNED, "mode": "server", "max_model_len": 4_096}
    result = review(snapshot, _load)
    step: Any = result.recommendations["rollout_inference"]["step"]
    assert step["waves"] > 1
    assert [option["label"] for option in step["options"]] == ["current", "one wave"]
    assert "CALCULATOR_STEP_COLLECTS_IN_WAVES" in {issue.code for issue in result.findings}


def test_missing_inputs_make_the_recommendation_unavailable_not_an_error(snap) -> None:
    snapshot = _snapshot(snap, dict(snap.TUNED))
    del snapshot["execution_targets"]
    result = review(snapshot, _load)
    unavailable: Any = result.recommendations["rollout_inference"]["unavailable"]
    assert "not recorded" in unavailable

    def offline(repo_id: str, revision: str | None) -> Architecture:
        raise OSError("offline")

    result = review(_snapshot(snap, dict(snap.TUNED)), offline)
    assert result.recommendations["rollout_inference"] == {"unavailable": "OSError: offline"}


def test_calculator_reports_the_recorded_kv_capacity(snap) -> None:
    per_token = LFM.kv_bytes_per_token()
    engine = {
        **snap.TUNED,
        "max_num_seqs": 40,
        "max_model_len": 8_192,
        "gpu_memory_utilization": 0.5,
        "kv_cache_memory_bytes": 4 * 1024**3,
    }
    result = review(_snapshot(snap, engine), _load)
    capacity: Any = result.recommendations["rollout_inference"]["current_kv_capacity"]
    assert capacity["source"] == "kv_cache_memory_bytes"
    assert capacity["tokens"] == 4 * 1024**3 // per_token
    assert capacity["sequences_at_max_model_len"] == 4 * 1024**3 // (8_192 * per_token)
    (issue,) = [issue for issue in result.findings if issue.code == "VLLM_KV_BYTES_OVERRIDES_UTILIZATION"]
    assert issue.severity == "info" and f"{capacity['tokens']:,} tokens" in issue.message
    # Without the byte budget the estimate follows gpu_memory_utilization.
    del engine["kv_cache_memory_bytes"]
    result = review(_snapshot(snap, engine), _load)
    capacity = result.recommendations["rollout_inference"]["current_kv_capacity"]
    assert capacity["source"] == "gpu_memory_utilization" and capacity["tokens"] > 0
    assert any(issue.code == "CALCULATOR_KV_CAPACITY" for issue in result.findings)


def test_an_offloaded_trl_trainer_returns_its_memory_to_the_rollout_kv_cache(snap) -> None:
    engine = {**snap.TUNED, "max_num_seqs": 40, "max_num_batched_tokens": 16_384}
    resident = review(_snapshot(snap, engine), _load).recommendations["rollout_inference"]
    snapshot = _snapshot(snap, engine)
    snapshot["training"]["resolved"]["runtime"] = {"parameter_offload": True, "optimizer_offload": False}
    offloaded = review(snapshot, _load).recommendations["rollout_inference"]

    resident_memory: Any = resident["memory_gb"]
    offloaded_memory: Any = offloaded["memory_gb"]
    task: Any = offloaded["task"]
    assert task["colocated_trainer_gb"] == 0.5
    assert task["trainer_offloaded_from_gb"] == resident["task"]["colocated_trainer_gb"]  # type: ignore[index]
    assert offloaded_memory["trainer"] == 0.5
    # The engine stays colocated (pinned KV, sleep between updates) and its budget grows by the trainer it no
    # longer shares the device with.
    assert offloaded["engine"]["mode"] == "colocate"  # type: ignore[index]
    assert offloaded["engine"]["sleep_during_optimization"] is True  # type: ignore[index]
    assert offloaded["engine"]["gpu_memory_utilization"] >= resident["engine"]["gpu_memory_utilization"]  # type: ignore[index]
    assert (
        offloaded_memory["kv_cache"] + offloaded_memory["free"] > resident_memory["kv_cache"] + resident_memory["free"]
    )
    assert any("runtime.parameter_offload" in note for note in offloaded["notes"])  # type: ignore[union-attr]


def test_offload_on_another_backend_keeps_the_resident_trainer_estimate(snap) -> None:
    snapshot = _snapshot(snap, dict(snap.TUNED))
    snapshot["training"]["resolved"]["backend"] = "verl@abc"
    snapshot["training"]["resolved"]["runtime"] = {"parameter_offload": True}
    task: Any = review(snapshot, _load).recommendations["rollout_inference"]["task"]
    assert task["trainer_offloaded_from_gb"] is None
    assert task["colocated_trainer_gb"] > 0.5
