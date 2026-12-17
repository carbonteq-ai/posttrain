"""Tests for the training package API."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from posttrain.common import (
    Catalog,
    CatalogRef,
    EventObservation,
    ExecutionTarget,
    HubModelRef,
    InferenceBinding,
    JsonValue,
    LocalArtifactRef,
    MetricBatchObservation,
    MetricObservation,
    ModelVariant,
    ProducedArtifact,
    RunContext,
    TraceFactSet,
    TraceFactUpdateObservation,
    TraceObservation,
)
from posttrain.common.variants import QWEN_35_2B
from posttrain.data import (
    DatasetDescriptor,
    PreferenceDataset,
    PreferenceExample,
    RolloutDataset,
    RolloutExample,
    SupervisedDataset,
    SupervisedExample,
)
from posttrain.train import (
    QWEN35_DPO_SMOKE,
    QWEN35_GRPO_MTP_SMOKE,
    QWEN35_GRPO_SMOKE,
    QWEN35_RENDERER,
    QWEN35_SFT_SMOKE,
    ActiveGroupSampling,
    AdaptiveCurriculum,
    CAPOSettings,
    DPORequest,
    DynamicGroupSampling,
    EnvironmentRollout,
    EnvironmentRolloutEvidence,
    FullParameterUpdate,
    GDPOSettings,
    GRPOObservationFeatures,
    GRPORequest,
    GRPOSettings,
    LoRAUpdate,
    OnPolicyDistillationRequest,
    OnPolicyDistillationSettings,
    QLoRAUpdate,
    QuantizationPlan,
    SAMPORequest,
    SAMPOSettings,
    SFTRequest,
    SFTSettings,
    SFTValidationSettings,
    TrainingBinding,
    TrainingLoop,
    TrainingParallelism,
    TrainingRuntime,
    TransformRequest,
    distill,
    dpo,
    grpo,
    normalize_grpo_metrics,
    sft,
    transform,
)
from posttrain.train.backends.trl.common import BackendTrainingResult, callback_type, trainer_lifecycle
from posttrain.train.backends.trl.distillation import (
    _bounded_opd_rollout,
    _distillation_arguments,
    _refuse_removed_options,
)
from posttrain.train.backends.trl.distillation import (
    _rollout_function as _distillation_rollout_function,
)
from posttrain.train.backends.trl.policy_config import (
    _configure_liger_loss,
    _grpo_arguments,
    _grpo_runtime_attributes,
)
from posttrain.train.backends.trl.policy_optimization import _trainer_arguments
from posttrain.train.backends.trl.policy_rollouts import (
    _validate_group_relative_examples,
)
from posttrain.train.backends.trl.policy_rollouts import (
    rollout_function as _rollout_function,
)
from posttrain.train.backends.trl.policy_telemetry import (
    ActorUpdateTelemetry as _ActorUpdateTelemetry,
)
from posttrain.train.backends.trl.policy_telemetry import (
    actor_update_callback_type as _actor_update_callback_type,
)
from posttrain.train.backends.trl.policy_telemetry import (
    actor_update_trainer_type as _actor_update_trainer_type,
)
from posttrain.train.backends.trl.policy_telemetry import (
    normalize_live_metrics as _normalize_live_grpo_metrics,
)
from posttrain.train.backends.trl.update_totals import RolloutUpdateTotals
from posttrain.train.catalog_schema import TrainingRuntimeSchema, decode_training_selection
from posttrain.train.online_rl import AgenticTurn
from posttrain.train.results import TrainingSummary
from pydantic import ValidationError


@dataclass
class Observer:
    events: list[EventObservation] = field(default_factory=list)
    metrics_seen: list[MetricBatchObservation] = field(default_factory=list)
    artifacts: list[ProducedArtifact] = field(default_factory=list)
    traces: list[TraceObservation] = field(default_factory=list)
    trace_fact_updates: list[TraceFactUpdateObservation] = field(default_factory=list)

    def event(self, observation: EventObservation) -> None:
        self.events.append(observation)

    def metric(self, observation: MetricObservation) -> None:
        self.metrics_seen.append(MetricBatchObservation({observation.name: observation.value}, observation.step))

    def metrics(self, observation: MetricBatchObservation) -> None:
        self.metrics_seen.append(observation)

    def trace(self, observation: TraceObservation) -> None:
        self.traces.append(observation)

    def trace_fact_update(self, observation: TraceFactUpdateObservation) -> None:
        self.trace_fact_updates.append(observation)

    def artifact(self, artifact: ProducedArtifact) -> None:
        self.artifacts.append(artifact)


def _supervised() -> SupervisedDataset:
    return SupervisedDataset(
        "gsm8k-sft-smoke-v1",
        "a" * 40,
        (
            SupervisedExample(
                "gsm8k/train/0",
                (
                    {"role": "user", "content": "What is 2 + 2?"},
                    {"role": "assistant", "content": "#### 4"},
                ),
                (1,),
            ),
        ),
    )


def _validation_supervised() -> SupervisedDataset:
    return SupervisedDataset(
        "gsm8k-sft-validation-v1",
        "b" * 40,
        (
            SupervisedExample(
                "gsm8k/validation/0",
                (
                    {"role": "user", "content": "What is 3 + 3?"},
                    {"role": "assistant", "content": "#### 6"},
                ),
                (1,),
            ),
        ),
    )


def _preferences() -> PreferenceDataset:
    return PreferenceDataset(
        "gsm8k-dpo-smoke-v1",
        "a" * 40,
        (
            PreferenceExample(
                "gsm8k/train/0",
                ({"role": "user", "content": "What is 2 + 2?"},),
                ({"role": "assistant", "content": "#### 4"},),
                ({"role": "assistant", "content": "#### 5"},),
                1.0,
                0.0,
                rejected_trace_id="trace-1",
            ),
        ),
    )


def _rollouts() -> RolloutDataset:
    return RolloutDataset(
        "gsm8k-grpo-smoke-v1",
        "a" * 40,
        (RolloutExample("gsm8k/train/0", "What is 2 + 2?", {"task_index": 0}),),
    )


@dataclass
class FakeRLBridge:
    dataset: RolloutDataset = field(default_factory=_rollouts)
    live_observed_trace_ids: set[str] = field(default_factory=set)

    async def run(self, batch, generator) -> tuple[EnvironmentRollout, ...]:
        del generator
        return tuple(
            EnvironmentRollout(
                example_id=example_id,
                prompt_ids=(1, 2),
                completion_ids=(10, 11, 12),
                sampling_logprobs=(-0.1, -0.2, -0.3),
                env_mask=(True, True, True),
                reward=1.0,
                is_truncated=False,
                trace=TraceObservation(
                    "test",
                    f"trace-{index}",
                    {"example_id": example_id, "step": batch.step},
                    facts=(
                        TraceFactSet(
                            namespace="test.v1",
                            calculator_version="1",
                            measures={"model_output_tokens": 3},
                        ),
                    ),
                ),
            )
            for index, example_id in enumerate(batch.example_ids)
        )

    def finalize(self) -> tuple[ProducedArtifact, ...]:
        return ()

    def mark_live_observed(self, external_id: str) -> None:
        self.live_observed_trace_ids.add(external_id)


@dataclass
class TruncatedRLBridge(FakeRLBridge):
    async def run(self, batch, generator) -> tuple[EnvironmentRollout, ...]:
        rollouts = await super().run(batch, generator)
        return tuple(replace(rollout, is_truncated=True) for rollout in rollouts)


@dataclass
class EndingLabelledRLBridge(FakeRLBridge):
    """Traces carry the episode ending the Verifiers evidence records."""

    endings: tuple[str, ...] = ("completed",)
    calls: int = 0

    async def run(self, batch, generator) -> tuple[EnvironmentRollout, ...]:
        rollouts = await super().run(batch, generator)
        ending = self.endings[self.calls % len(self.endings)]
        self.calls += 1
        return tuple(
            replace(
                rollout,
                is_truncated=ending not in {"completed", "error"},
                trace=replace(rollout.trace, attributes={"episode_ending": ending}),
            )
            for rollout in rollouts
        )


def test_environment_rollout_rejects_nonfinite_sampling_logprobs() -> None:
    with pytest.raises(ValueError, match="sampling logprobs must be finite"):
        EnvironmentRollout(
            example_id="gsm8k/train/0",
            prompt_ids=(1,),
            completion_ids=(2,),
            sampling_logprobs=(float("-inf"),),
            env_mask=(True,),
            reward=1.0,
            is_truncated=False,
            trace=TraceObservation("test", "trace-nonfinite", {}),
        )


@dataclass
class FailingFinalizeBridge(FakeRLBridge):
    def finalize(self) -> tuple[ProducedArtifact, ...]:
        raise RuntimeError("finalize failed")


@dataclass
class TrackingFinalizeBridge(FakeRLBridge):
    finalized: bool = False

    def finalize(self) -> tuple[ProducedArtifact, ...]:
        self.finalized = True
        return ()


@dataclass
class EvidenceReplayBridge(FakeRLBridge):
    def evidence(self) -> EnvironmentRolloutEvidence:
        return EnvironmentRolloutEvidence(
            metrics=(
                MetricBatchObservation(
                    {
                        "train/rl/rollouts_completed": 8.0,
                        "train/rl/reward_std": 0.25,
                    },
                    step=3,
                    attributes={"observation_source": "verifiers"},
                ),
            ),
        )


@dataclass(frozen=True)
class FakeEnvironment:
    id: str = "gsm8k-train-candidates"
    revision: str = "a" * 40


@dataclass
class LazySupervisedSource:
    dataset: SupervisedDataset = field(default_factory=_supervised)
    loads: int = 0

    @property
    def descriptor(self) -> DatasetDescriptor:
        return self.dataset.descriptor

    def load(self) -> SupervisedDataset:
        self.loads += 1
        return self.dataset


def _context(workspace: Path, observer: Observer) -> RunContext:
    return _run_context(workspace, observer)


def _run_context(
    workspace: Path,
    observer: Observer,
    *,
    job_kind: str = "train/sft",
    run_id: str = "runs/sft-smoke",
) -> RunContext:
    return RunContext(
        project_id="projects/gsm8k",
        work_package_id="work-packages/gsm8k-slice-3",
        run_id=run_id,
        job_kind=job_kind,
        job_definition_version="1",
        workspace=workspace,
        observer=observer,
    )


def _target(identifier: str = "targets/local-cuda-8gb") -> ExecutionTarget:
    return ExecutionTarget(identifier, "1", "nvidia-cuda", 8, {"world_size": 1})


def _training(
    *, target: ExecutionTarget | None = None, update: FullParameterUpdate | LoRAUpdate | QLoRAUpdate | None = None
) -> TrainingBinding:
    return TrainingBinding(
        "training/qwen3.5-trl-test@1",
        "1",
        "trl@1.8.0",
        QWEN35_RENDERER,
        update or QLoRAUpdate(),
        target or _target(),
        TrainingParallelism(sequence_length_divisor=2),
        TrainingRuntime(global_batch_size=2),
    )


def _inference(
    model: ModelVariant,
    *,
    target: ExecutionTarget | None = None,
    max_model_len: int = 640,
    max_tokens: int = 384,
    speculative: bool = False,
    kv_cache_dtype: str | None = None,
) -> InferenceBinding:
    engine: dict[str, JsonValue] = {
        "mode": "colocate",
        "sleep_during_optimization": True,
        "gpu_memory_utilization": 0.2,
        "tensor_parallel_size": 1,
        "max_model_len": max_model_len,
        "text_only": True,
        "skip_mm_profiling": True,
        "enforce_eager": True,
        "kv_cache_memory_bytes": 64 * 1024 * 1024,
        "weight_sync_mode": "lora",
        "weight_name_prefix": "language_model.",
    }
    if speculative:
        engine["speculative_config"] = {
            "method": "mtp",
            "num_speculative_tokens": 1,
        }
    if kv_cache_dtype is not None:
        engine["kv_cache_dtype"] = kv_cache_dtype
    return InferenceBinding(
        "inference/qwen3.5-2b-grpo-test@1",
        "1",
        model,
        "vllm@0.25.1",
        model.renderer_contract,
        engine,
        {"max_tokens": max_tokens, "temperature": 0.8, "top_p": 1.0},
        target or _target("targets/rollout-cuda-8gb"),
        ("rollout",),
    )


def _teacher_inference(model: ModelVariant) -> InferenceBinding:
    return InferenceBinding(
        "inference/qwen3.5-teacher-score-test@1",
        "1",
        model,
        "vllm@0.25.1",
        model.renderer_contract,
        {"base_url": "http://teacher.invalid:8000", "max_model_len": 640},
        {"temperature": 1.0},
        _target("targets/teacher-cuda-8gb"),
        ("teacher-score",),
    )


def test_training_runtime_is_closed_and_validates_normalized_values() -> None:
    with pytest.raises(ValueError, match="positive integers"):
        TrainingRuntime(global_batch_size=0)
    with pytest.raises(ValueError, match="finite positive number"):
        TrainingRuntime(timeout_seconds=float("inf"))
    with pytest.raises(ValidationError, match="extra_forbidden"):
        TrainingRuntimeSchema.model_validate({"global_batch_size": 2, "use_liger_kernel": True})
    with pytest.raises(ValidationError, match="int_type"):
        TrainingRuntimeSchema.model_validate({"nodes": "1"})


def _distillation_request() -> OnPolicyDistillationRequest:
    fingerprint = "f" * 64
    student = replace(QWEN_35_2B, tokenizer_fingerprint=fingerprint)
    teacher = replace(
        QWEN_35_2B,
        id="models/qwen3.5-2b-teacher@test",
        tokenizer_fingerprint=fingerprint,
    )
    settings = OnPolicyDistillationSettings(
        "qwen3.5/on-policy-distill-test@1",
        TrainingLoop(max_steps=1, max_length=640, per_device_batch_size=2),
        num_generations=2,
        max_prompt_length=256,
        max_completion_length=384,
    )
    return OnPolicyDistillationRequest(
        student=student,
        teacher=teacher,
        bridge=FakeRLBridge(),
        settings=settings,
        environment=FakeEnvironment(),
        training=_training(),
        rollout_inference=_inference(student),
        teacher_inference=_teacher_inference(teacher),
    )


def _backend(_: RunContext, __: object, *args: object) -> BackendTrainingResult:
    output_dir = args[-1]
    assert isinstance(output_dir, Path)
    root = output_dir.parent
    adapter = root / "adapter"
    checkpoint = output_dir / "checkpoint-2"
    adapter.mkdir()
    checkpoint.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    (checkpoint / "trainer_state.json").write_text("{}")
    summary_file = root / "training-summary.json"
    summary_file.write_text("{}")
    return BackendTrainingResult(TrainingSummary(2, 0.5, 1.0, 2.0, 2.0), adapter, checkpoint, summary_file)


@pytest.mark.parametrize(
    "values",
    [
        (0, 0.5, 1.0, 2.0, 2.0),
        (1, float("nan"), 1.0, 2.0, 2.0),
        (1, 0.5, -1.0, 2.0, 2.0),
        (1, 0.5, 1.0, -2.0, 2.0),
    ],
)
def test_completed_training_summary_rejects_invalid_values(values: tuple[int, float, float, float, float]) -> None:
    with pytest.raises(ValueError):
        TrainingSummary(*values)


def test_backend_result_requires_workspace_scoped_existing_outputs(tmp_path: Path) -> None:
    workspace = (tmp_path / "workspace").resolve()
    workspace.mkdir()
    outside = (tmp_path / "outside").resolve()
    outside.mkdir()
    summary = workspace / "summary.json"
    summary.write_text("{}")
    result = BackendTrainingResult(TrainingSummary(1, 0.5, 1.0, 1.0, 1.0), outside, None, summary)

    with pytest.raises(ValueError, match="inside the run workspace"):
        result.validate(workspace)

    missing_model = workspace / "missing-model"
    result = replace(result, model_dir=missing_model)
    with pytest.raises(FileNotFoundError, match="missing-model"):
        result.validate(workspace)


def test_trainer_lifecycle_closes_distributed_runtime_after_failure() -> None:
    closed: list[bool] = []
    trainer = SimpleNamespace(accelerator=SimpleNamespace(end_training=lambda: closed.append(True)))

    with pytest.raises(RuntimeError, match="training failed"):
        with trainer_lifecycle(trainer):
            raise RuntimeError("training failed")

    assert closed == [True]


def test_trainer_lifecycle_closes_async_collection_before_distributed_runtime() -> None:
    closed: list[str] = []
    trainer = SimpleNamespace(
        accelerator=SimpleNamespace(end_training=lambda: closed.append("accelerator")),
        _posttrain_async_collection_runtime=SimpleNamespace(close=lambda: closed.append("rollouts")),
    )

    with trainer_lifecycle(trainer):
        pass

    assert closed == ["rollouts", "accelerator"]


def test_trainer_lifecycle_keeps_training_error_when_shutdown_fails() -> None:
    closed: list[str] = []

    def failing_close() -> None:
        raise RuntimeError("wake_up out of memory")

    trainer = SimpleNamespace(
        accelerator=SimpleNamespace(end_training=lambda: closed.append("accelerator")),
        _posttrain_async_collection_runtime=SimpleNamespace(close=failing_close),
    )

    with pytest.raises(ValueError, match="training failed") as raised:
        with trainer_lifecycle(trainer):
            raise ValueError("training failed")

    assert any("wake_up out of memory" in note for note in raised.value.__notes__)
    assert closed == ["accelerator"]


def test_trainer_lifecycle_reports_shutdown_failure_after_success() -> None:
    def failing_close() -> None:
        raise RuntimeError("wake_up out of memory")

    trainer = SimpleNamespace(
        accelerator=SimpleNamespace(end_training=lambda: None),
        _posttrain_async_collection_runtime=SimpleNamespace(close=failing_close),
    )

    with pytest.raises(RuntimeError, match="wake_up out of memory"):
        with trainer_lifecycle(trainer):
            pass


def test_sft_operation_separates_adapter_recovery_and_summary_artifacts() -> None:
    observer = Observer()
    with tempfile.TemporaryDirectory() as raw:
        context = _context(Path(raw).resolve(), observer)
        result = sft(
            context,
            SFTRequest(QWEN_35_2B, _supervised(), QWEN35_SFT_SMOKE, _training()),
            runner=_backend,
        )
    assert result.model.form == "adapter"
    assert result.model.parent == result.source_model.id
    assert result.model.provenance["parameter_update_kind"] == "qlora"
    assert result.model_artifact.name.endswith("/sft/qlora/adapter")
    assert result.summary.global_step == 2
    assert [artifact.kind for artifact in observer.artifacts] == [
        "training-summary",
        "model-adapter",
        "training-checkpoint",
    ]
    assert observer.events[-1].name == "training_completed"


def test_training_operation_records_retention_manifest(tmp_path: Path) -> None:
    observer = Observer()

    def backend_with_retention(context, request, dataset, validation_dataset, output_dir):
        result = _backend(context, request, dataset, validation_dataset, output_dir)
        manifest = context.workspace / "retention-manifest.json"
        manifest.write_text('{"schema_version": 1, "status": "completed"}\n', encoding="utf-8")
        return replace(result, retention_manifest=manifest)

    sft(
        _context(tmp_path.resolve(), observer),
        SFTRequest(QWEN_35_2B, _supervised(), QWEN35_SFT_SMOKE, _training()),
        runner=backend_with_retention,
    )

    assert [artifact.kind for artifact in observer.artifacts] == [
        "training-summary",
        "training-retention-manifest",
        "model-adapter",
        "training-checkpoint",
    ]


def test_lora_and_full_updates_materialize_distinct_model_forms_and_artifact_kinds(tmp_path: Path) -> None:
    lora_observer = Observer()
    lora = sft(
        _context(tmp_path / "lora", lora_observer),
        SFTRequest(QWEN_35_2B, _supervised(), QWEN35_SFT_SMOKE, _training(update=LoRAUpdate())),
        runner=_backend,
    )
    full_observer = Observer()
    full = sft(
        _context(tmp_path / "full", full_observer),
        SFTRequest(QWEN_35_2B, _supervised(), QWEN35_SFT_SMOKE, _training(update=FullParameterUpdate())),
        runner=_backend,
    )

    assert lora.model.form == "adapter"
    assert lora.model_artifact.kind == "model-adapter"
    assert lora.model_artifact.name.endswith("/sft/lora/adapter")
    assert full.model.form == "full-finetuned"
    assert full.model_artifact.kind == "model-weights"
    assert full.model_artifact.name.endswith("/sft/full/weights")


def test_training_preflight_rejects_double_quantization_and_update_mode_drift(tmp_path: Path) -> None:
    quantized = replace(
        QWEN_35_2B,
        id="models/qwen3.5-2b@awq-test",
        form="weight-quantized",
        quantization={"method": "awq", "bits": 4},
        parent=QWEN_35_2B.id,
    )
    with pytest.raises(ValueError, match="persistent weight-quantized"):
        SFTRequest(quantized, _supervised(), QWEN35_SFT_SMOKE, _training())

    local = tmp_path / "adapter"
    local.mkdir()
    adapter = replace(
        QWEN_35_2B,
        id="models/qwen3.5-2b/sft-qlora-test",
        artifact=LocalArtifactRef(local, "a" * 64),
        form="adapter",
        revision=None,
        digest="a" * 64,
        parent=QWEN_35_2B.id,
        provenance={"parameter_update_kind": "qlora"},
    )
    with pytest.raises(ValueError, match="produced with 'qlora'"):
        SFTRequest(adapter, _supervised(), QWEN35_SFT_SMOKE, _training(update=LoRAUpdate()))


def test_canonical_sft_request_uses_settings_and_explicit_training_binding() -> None:
    observer = Observer()
    source = LazySupervisedSource()
    with tempfile.TemporaryDirectory() as raw:
        result = sft(
            _run_context(Path(raw).resolve(), observer),
            SFTRequest(
                model=QWEN_35_2B,
                data=source,
                settings=QWEN35_SFT_SMOKE,
                training=_training(),
            ),
            runner=_backend,
        )

    assert isinstance(QWEN35_SFT_SMOKE, SFTSettings)
    assert source.loads == 1
    assert result.model.parent == QWEN_35_2B.id
    assert observer.events[0].attributes["training_settings_id"] == QWEN35_SFT_SMOKE.id
    assert observer.events[0].attributes["work_package_id"] == "work-packages/gsm8k-slice-3"


def test_sft_resumes_latest_complete_checkpoint_from_retained_workspace(tmp_path: Path) -> None:
    workspace = (tmp_path / "workspace").resolve()
    checkpoint = workspace / "training/sft/trainer/checkpoint-4"
    checkpoint.mkdir(parents=True)
    for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state_0.pth"):
        (checkpoint / name).write_bytes(name.encode())
    observed: list[LocalArtifactRef | None] = []

    def runner(context, request, dataset, validation_dataset, output_dir):
        observed.append(request.resume_from)
        return _backend(context, request, dataset, validation_dataset, output_dir)

    sft(
        _run_context(workspace, Observer()),
        SFTRequest(QWEN_35_2B, _supervised(), QWEN35_SFT_SMOKE, _training()),
        runner=runner,
    )

    assert observed[0] is not None
    assert observed[0].path == checkpoint


def test_sft_refuses_retained_progress_without_complete_checkpoint(tmp_path: Path) -> None:
    workspace = (tmp_path / "workspace").resolve()
    checkpoint = workspace / "training/sft/trainer/checkpoint-4"
    checkpoint.mkdir(parents=True)
    (checkpoint / "trainer_state.json").write_text("{}", encoding="utf-8")

    with pytest.raises(RuntimeError, match="no complete recovery checkpoint"):
        sft(
            _run_context(workspace, Observer()),
            SFTRequest(QWEN_35_2B, _supervised(), QWEN35_SFT_SMOKE, _training()),
            runner=_backend,
        )


def test_transform_materializes_catalog_resolvable_child_variant(tmp_path: Path) -> None:
    observer = Observer()
    source = QWEN_35_2B
    plan = QuantizationPlan(
        "qwen3.5-2b/awq-4bit-test-v1",
        "1",
        "awq",
        "awq-test-recipe-v1",
        "a" * 64,
        "int4-group128",
        output_weight_precision="int4",
        output_quantization={"bits": 4, "group_size": 128},
    )

    def runner(context, request, output_dir):
        del context, request
        output_dir.mkdir(parents=True)
        (output_dir / "model.safetensors").write_bytes(b"quantized-weights")
        (output_dir / "posttrain-quantization-summary.json").write_text(
            '{"runtime_versions":{"llmcompressor":"0.12.1.dev71+g655b83d1"}}',
            encoding="utf-8",
        )
        return output_dir

    result = transform(
        _run_context(tmp_path.resolve(), observer),
        TransformRequest(source, plan, _target(), "models/qwen3.5-2b@awq-int4-test"),
        runner=runner,
    )
    catalog = Catalog.open(
        {"layer_id": "framework-test", "model": {source.id: source}},
        overlays=(
            {
                "layer_id": "run-output-test",
                "model": {result.model.id: result.model},
            },
        ),
        scope="projects/gsm8k",
    )
    resolved = catalog.resolve(CatalogRef("model", result.model.id))

    assert resolved.value == result.model
    assert resolved.source_layer == "overlay"
    assert result.model.form == "weight-quantized"
    assert result.model.parent == source.id
    assert result.model.quantization["method"] == "awq"
    assert result.artifact.reference == result.model.artifact
    assert result.artifact.metadata["runtime_versions"] == {"llmcompressor": "0.12.1.dev71+g655b83d1"}
    assert result.model.provenance["runtime_versions"] == {"llmcompressor": "0.12.1.dev71+g655b83d1"}


def test_sft_materializes_trainer_neutral_source_once_and_passes_snapshot_to_backend() -> None:
    observer = Observer()
    source = LazySupervisedSource()
    snapshots: list[SupervisedDataset] = []

    def backend(context, request, dataset, validation_dataset, output_dir):
        assert validation_dataset is None
        snapshots.append(dataset)
        return _backend(context, request, dataset, output_dir)

    with tempfile.TemporaryDirectory() as raw:
        context = _context(Path(raw).resolve(), observer)
        sft(
            context,
            SFTRequest(QWEN_35_2B, source, QWEN35_SFT_SMOKE, _training()),
            runner=backend,
        )

    assert source.loads == 1
    assert snapshots == [source.dataset]
    assert observer.events[0].attributes["dataset_schema_version"] == 1


def test_sft_materializes_disjoint_validation_source_and_records_identity() -> None:
    observer = Observer()
    train_source = LazySupervisedSource()
    validation_source = LazySupervisedSource(_validation_supervised())
    snapshots: list[tuple[SupervisedDataset, SupervisedDataset | None]] = []

    def backend(context, request, dataset, validation_dataset, output_dir):
        snapshots.append((dataset, validation_dataset))
        return _backend(context, request, dataset, validation_dataset, output_dir)

    settings = SFTSettings(
        "qwen3.5-2b/sft-validation-test",
        TrainingLoop(max_steps=2),
        validation=SFTValidationSettings(steps=1, on_start=True),
    )
    with tempfile.TemporaryDirectory() as raw:
        result = sft(
            _context(Path(raw).resolve(), observer),
            SFTRequest(
                QWEN_35_2B,
                train_source,
                settings,
                _training(),
                validation_data=validation_source,
            ),
            runner=backend,
        )

    assert train_source.loads == 1
    assert validation_source.loads == 1
    assert snapshots == [(train_source.dataset, validation_source.dataset)]
    assert observer.events[0].attributes["validation_dataset_id"] == validation_source.dataset.id
    assert result.model_artifact.metadata["validation_dataset_revision"] == validation_source.dataset.revision


def test_sft_requires_validation_source_and_schedule_together() -> None:
    settings = SFTSettings(
        "qwen3.5-2b/sft-validation-test",
        TrainingLoop(max_steps=2),
        validation=SFTValidationSettings(steps=1),
    )
    with pytest.raises(ValueError, match="selected together"):
        SFTRequest(QWEN_35_2B, _supervised(), settings, _training())
    with pytest.raises(ValueError, match="selected together"):
        SFTRequest(
            QWEN_35_2B,
            _supervised(),
            QWEN35_SFT_SMOKE,
            _training(),
            validation_data=_validation_supervised(),
        )


def test_sft_rejects_example_overlap_between_train_and_validation() -> None:
    settings = SFTSettings(
        "qwen3.5-2b/sft-validation-test",
        TrainingLoop(max_steps=2),
        validation=SFTValidationSettings(steps=1),
    )
    with tempfile.TemporaryDirectory() as raw:
        with pytest.raises(ValueError, match="datasets overlap"):
            sft(
                _context(Path(raw).resolve(), Observer()),
                SFTRequest(
                    QWEN_35_2B,
                    _supervised(),
                    settings,
                    _training(),
                    validation_data=_supervised(),
                ),
                runner=_backend,
            )


def test_sft_rejects_source_that_changes_its_declared_identity() -> None:
    source = LazySupervisedSource()

    class DriftedSource:
        descriptor = DatasetDescriptor("drifted", "declared", "supervised", num_examples=1)

        def load(self):
            return source.dataset

    with tempfile.TemporaryDirectory() as raw:
        context = _context(Path(raw).resolve(), Observer())
        with pytest.raises(ValueError, match="declared descriptor"):
            sft(
                context,
                SFTRequest(
                    QWEN_35_2B,
                    DriftedSource(),
                    QWEN35_SFT_SMOKE,
                    _training(),
                ),
                runner=_backend,
            )


def test_dpo_operation_preserves_preference_dataset_identity() -> None:
    observer = Observer()
    with tempfile.TemporaryDirectory() as raw:
        context = _context(Path(raw).resolve(), observer)
        result = dpo(
            context,
            DPORequest(QWEN_35_2B, _preferences(), QWEN35_DPO_SMOKE, _training()),
            runner=_backend,
        )
    assert result.technique == "dpo"
    assert result.model_artifact.metadata["dataset_id"] == "gsm8k-dpo-smoke-v1"


def test_grpo_operation_reuses_training_artifact_contract() -> None:
    observer = Observer()
    model = QWEN_35_2B
    target = _target()
    rollout_target = _target("targets/rollout-cuda-8gb")
    inference = _inference(model, target=rollout_target)
    with tempfile.TemporaryDirectory() as raw:
        context = _run_context(
            Path(raw).resolve(),
            observer,
            job_kind="train/grpo",
            run_id="runs/grpo-smoke",
        )
        result = grpo(
            context,
            GRPORequest(
                policy=model,
                bridge=FakeRLBridge(),
                settings=QWEN35_GRPO_SMOKE,
                environment=FakeEnvironment(),
                training=_training(target=target),
                inference=inference,
            ),
            runner=_backend,
        )
    assert result.technique == "grpo"
    assert result.model_artifact.metadata["dataset_id"] == "gsm8k-grpo-smoke-v1"
    assert observer.events[0].attributes["target_id"] == target.id
    assert observer.events[0].attributes["rollout_target_id"] == rollout_target.id


def test_grpo_replays_trace_evidence_after_training_without_decreasing_metric_step(
    tmp_path: Path,
) -> None:
    observer = Observer()
    model = QWEN_35_2B
    request = GRPORequest(
        policy=model,
        bridge=EvidenceReplayBridge(),
        settings=QWEN35_GRPO_SMOKE,
        environment=FakeEnvironment(),
        training=_training(),
        inference=_inference(model),
    )

    def backend(
        context: RunContext,
        value: GRPORequest,
        output_dir: Path,
    ) -> BackendTrainingResult:
        context.metrics({"train/loss": 0.25}, step=15)
        return _backend(context, value, output_dir)

    grpo(_context(tmp_path, observer), request, runner=backend)

    replay = next(batch for batch in observer.metrics_seen if "train/rl/reward_std" in batch.values)
    assert "train/rl/rollouts_completed" not in replay.values
    assert replay.step is None
    assert replay.attributes["source_step"] == 3
    assert replay.attributes["observation_source"] == "verifiers"


def test_grpo_prefers_live_retained_population_signal_over_terminal_trace_replay(
    tmp_path: Path,
) -> None:
    observer = Observer()
    model = QWEN_35_2B
    request = GRPORequest(
        policy=model,
        bridge=EvidenceReplayBridge(),
        settings=QWEN35_GRPO_SMOKE,
        environment=FakeEnvironment(),
        training=_training(),
        inference=_inference(model),
    )

    def backend(
        context: RunContext,
        value: GRPORequest,
        output_dir: Path,
    ) -> BackendTrainingResult:
        context.metrics(
            {
                "train/rl/reward_std": 0.5,
                "train/rl/group_zero_variance_fraction": 0.125,
            },
            step=3,
        )
        return _backend(context, value, output_dir)

    grpo(_context(tmp_path, observer), request, runner=backend)

    reward_std_batches = [batch for batch in observer.metrics_seen if "train/rl/reward_std" in batch.values]
    assert len(reward_std_batches) == 1
    assert reward_std_batches[0].step == 3
    assert reward_std_batches[0].values["train/rl/reward_std"] == 0.5
    assert reward_std_batches[0].values["train/rl/group_zero_variance_fraction"] == 0.125


def test_grpo_replays_trace_population_when_verl_does_not_emit_it_live(
    tmp_path: Path,
) -> None:
    observer = Observer()
    model = QWEN_35_2B
    request = GRPORequest(
        policy=model,
        bridge=EvidenceReplayBridge(),
        settings=QWEN35_GRPO_SMOKE,
        environment=FakeEnvironment(),
        training=replace(_training(), backend="verl@0.7.0"),
        inference=_inference(model),
    )

    grpo(_context(tmp_path, observer), request, runner=_backend)

    replay = next(batch for batch in observer.metrics_seen if "train/rl/reward_std" in batch.values)
    assert replay.values["train/rl/rollouts_completed"] == 8.0
    assert replay.step is None
    assert replay.attributes["source_step"] == 3


def test_failed_trl_backend_replays_full_terminal_population_evidence(tmp_path: Path) -> None:
    observer = Observer()
    model = QWEN_35_2B
    request = GRPORequest(
        policy=model,
        bridge=EvidenceReplayBridge(),
        settings=QWEN35_GRPO_SMOKE,
        environment=FakeEnvironment(),
        training=_training(),
        inference=_inference(model),
    )

    def failing_backend(
        context: RunContext,
        value: GRPORequest,
        output_dir: Path,
    ) -> BackendTrainingResult:
        del context, value, output_dir
        raise RuntimeError("rollout failed after terminal trace persistence")

    with pytest.raises(RuntimeError, match="rollout failed"):
        grpo(_context(tmp_path, observer), request, runner=failing_backend)

    replay = next(batch for batch in observer.metrics_seen if "train/rl/reward_std" in batch.values)
    assert replay.values["train/rl/rollouts_completed"] == 8.0
    assert replay.attributes["source_step"] == 3


def test_distillation_operation_records_teacher_student_and_native_trace_contract() -> None:
    observer = Observer()
    request = _distillation_request()
    with tempfile.TemporaryDirectory() as raw:
        context = _run_context(
            Path(raw).resolve(),
            observer,
            job_kind="train.distill",
            run_id="runs/distill-smoke",
        )
        result = distill(context, request, runner=_backend)

    assert result.technique == "distill"
    assert result.source_model.id == request.student.id
    assert result.model.tokenizer_fingerprint == request.student.tokenizer_fingerprint
    assert result.teacher_scoring is not None
    assert result.teacher_scoring.teacher.id == request.teacher.id
    assert result.teacher_scoring.mode == "exact-token"
    assert result.teacher_scoring.inference_binding_id == request.teacher_inference.id
    assert result.teacher_scoring.inference_binding_revision == request.teacher_inference.revision
    assert result.teacher_scoring.backend == request.teacher_inference.backend
    assert observer.events[0].attributes["teacher_model_variant_id"] == request.teacher.id
    assert any("train/distill/loss" in batch.values for batch in observer.metrics_seen)
    assert all("train/distill/teacher_failures" not in batch.values for batch in observer.metrics_seen)


def test_online_training_preserves_backend_failure_when_trace_finalization_also_fails(tmp_path: Path) -> None:
    request = GRPORequest(
        policy=QWEN_35_2B,
        bridge=FailingFinalizeBridge(),
        settings=QWEN35_GRPO_SMOKE,
        environment=FakeEnvironment(),
        training=_training(),
        inference=_inference(QWEN_35_2B),
    )

    def fail_backend(_: RunContext, __: GRPORequest, ___: Path) -> BackendTrainingResult:
        raise RuntimeError("training failed")

    with pytest.raises(RuntimeError, match="training failed") as captured:
        grpo(_context(tmp_path, Observer()), request, runner=fail_backend)

    assert captured.value.__notes__ == ["environment trace finalization also failed: RuntimeError: finalize failed"]


def test_online_training_validates_backend_outputs_before_finalizing_traces(tmp_path: Path) -> None:
    bridge = TrackingFinalizeBridge()
    request = GRPORequest(
        policy=QWEN_35_2B,
        bridge=bridge,
        settings=QWEN35_GRPO_SMOKE,
        environment=FakeEnvironment(),
        training=_training(),
        inference=_inference(QWEN_35_2B),
    )

    def invalid_backend(_: RunContext, __: GRPORequest, output_dir: Path) -> BackendTrainingResult:
        outside = output_dir.parents[3] / "outside-model"
        outside.mkdir()
        summary = output_dir.parent / "summary.json"
        summary.write_text("{}")
        return BackendTrainingResult(TrainingSummary(1, 0.5, 1.0, 1.0, 1.0), outside, None, summary)

    with pytest.raises(ValueError, match="inside the run workspace"):
        grpo(_context(tmp_path, Observer()), request, runner=invalid_backend)

    assert bridge.finalized is False


def test_distillation_request_rejects_missing_or_mismatched_tokenizer_fingerprints() -> None:
    request = _distillation_request()
    with pytest.raises(ValueError, match="immutable.*fingerprints"):
        replace(request, student=replace(request.student, tokenizer_fingerprint=None))
    with pytest.raises(ValueError, match="identical.*token-id"):
        replace(request, teacher=replace(request.teacher, tokenizer_fingerprint="e" * 64))


def test_distillation_request_rejects_wrong_teacher_purpose_and_model() -> None:
    request = _distillation_request()
    with pytest.raises(ValueError, match="teacher-score purpose"):
        replace(request, teacher_inference=replace(request.teacher_inference, purpose=("eval",)))
    with pytest.raises(ValueError, match="must select the teacher"):
        replace(request, teacher_inference=replace(request.teacher_inference, model=request.student))


def test_distillation_backend_fixes_the_full_distribution_reverse_kl_contract(tmp_path: Path) -> None:
    request = _distillation_request()
    arguments, engine = _distillation_arguments(request, tmp_path)

    assert arguments["beta"] == 1.0
    assert not {"max_length", "lmbda", "distillation_objective", "use_teacher_server", "use_vllm"} & arguments.keys()
    assert arguments["vllm_max_model_length"] == engine["max_model_length"] == 640
    assert engine["mode"] == "colocate"
    assert engine["weight_sync_mode"] == "lora"

    sampled_request = replace(
        request,
        rollout_inference=replace(
            request.rollout_inference,
            sampling={
                **request.rollout_inference.sampling,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "repetition_penalty": 1.1,
                "presence_penalty": 1.5,
            },
        ),
    )
    sampled_arguments, _ = _distillation_arguments(sampled_request, tmp_path)
    assert sampled_arguments["temperature"] == 1.0
    assert sampled_arguments["top_p"] == 0.95
    assert sampled_arguments["top_k"] == 20
    assert sampled_arguments["min_p"] == 0.0
    assert sampled_arguments["repetition_penalty"] == 1.1
    assert sampled_arguments["generation_kwargs"] == {"presence_penalty": 1.5}
    DistillationConfig = pytest.importorskip("trl.trainer.distillation_config").DistillationConfig

    config = DistillationConfig(**{**sampled_arguments, "use_cpu": True})
    assert config.beta == 1.0
    assert config.min_p == 0.0
    assert config.repetition_penalty == 1.1
    assert config.generation_kwargs == {"presence_penalty": 1.5}


def test_distillation_backend_configures_colocated_transformers_teacher(
    tmp_path: Path,
) -> None:
    request = _distillation_request()
    assert isinstance(request.teacher.artifact, HubModelRef)
    local_teacher = replace(
        request.teacher_inference,
        backend="transformers@4.57.6",
        engine={"mode": "colocate", "dtype": "bfloat16"},
    )

    arguments, _ = _distillation_arguments(replace(request, teacher_inference=local_teacher), tmp_path)

    assert arguments["teacher_model_revision"] == request.teacher.artifact.revision
    assert arguments["teacher_model_init_kwargs"] == {
        "revision": request.teacher.artifact.revision,
        "dtype": "bfloat16",
    }


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"distillation_loss": "sampled-token"}, "IW-OPD"),
        ({"logits_chunk_size": 1024}, "logits_chunk_size"),
        ({"use_liger_kernel": True}, "use_liger_kernel"),
    ],
)
def test_distillation_refuses_options_of_the_removed_iw_opd_trainer(
    options: dict[str, JsonValue], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _refuse_removed_options(options)
    _refuse_removed_options({"distillation_loss": "full-distribution", "use_liger_kernel": False})


def test_distillation_refuses_a_vllm_teacher_score_binding(tmp_path: Path) -> None:
    from posttrain.train.backends.trl.distillation import run_distillation

    request = _distillation_request()
    assert request.teacher_inference.backend.startswith("vllm@")

    with pytest.raises(ValueError, match="requires a transformers teacher-score binding"):
        run_distillation(_context(tmp_path, Observer()), request, tmp_path / "output")


def test_distillation_backend_translates_mtp_and_turboquant_rollout_options(tmp_path: Path) -> None:
    request = _distillation_request()
    rollout = _inference(
        request.student,
        max_model_len=640,
        speculative=True,
        kv_cache_dtype="turboquant_k8v4",
    )
    _, engine = _distillation_arguments(replace(request, rollout_inference=rollout), tmp_path)

    assert engine["speculative_config"] == {"method": "mtp", "num_speculative_tokens": 1}
    assert engine["engine_kwargs"] == {
        "revision": request.student.base.revision,
        "language_model_only": True,
        "skip_mm_profiling": True,
        "enforce_eager": True,
        "kv_cache_memory_bytes": 64 * 1024 * 1024,
        "kv_cache_dtype": "turboquant_k8v4",
        "dtype": "float16",
        "disable_log_stats": False,
    }


@pytest.mark.parametrize(
    ("speculative_config", "message"),
    [
        ({"method": "draft_model", "num_speculative_tokens": 1}, "only native MTP"),
        ({"method": "mtp", "num_speculative_tokens": 0}, "positive integer"),
    ],
)
def test_trl_backend_rejects_unsupported_speculative_configuration_before_trainer_construction(
    speculative_config: dict[str, JsonValue], message: str, tmp_path: Path
) -> None:
    request = _distillation_request()
    inference = _inference(request.student)
    inference = replace(inference, engine={**inference.engine, "speculative_config": speculative_config})

    with pytest.raises(ValueError, match=message):
        _distillation_arguments(replace(request, rollout_inference=inference), tmp_path)


def test_distillation_rollout_adapter_preserves_fresh_identity_masks_and_traces(monkeypatch, tmp_path: Path) -> None:
    observer = Observer()
    context = _context(tmp_path.resolve(), observer)
    request = _distillation_request()
    monkeypatch.setattr(
        "posttrain.train.backends.trl.online_rl.TrlPolicyGenerator",
        lambda *args: object(),
    )
    from posttrain.train import DistillationBatchLedger

    policy_revision = request.student.revision
    assert policy_revision is not None
    ledger = DistillationBatchLedger(policy_revision)
    rollout = _distillation_rollout_function(context, request, object(), ledger)
    trainer = SimpleNamespace(state=SimpleNamespace(global_step=3))
    inputs = [{"example_id": "gsm8k/train/0"}]

    output = rollout([[{"role": "user", "content": "What is 2 + 2?"}]], trainer, inputs=inputs)

    assert output["prompt_ids"] == [[1, 2]]
    assert output["prompt_lengths"] == [2]
    assert output["completion_ids"] == [[10, 11, 12]]
    assert output["completion_loss_mask"] == [[True, True, True]]
    assert output["logprobs"] == [[-0.1, -0.2, -0.3]]
    assert output["rollout_ids"] == ["trace-0"]
    trace_attributes = observer.traces[0].attributes
    assert trace_attributes["technique"] == "distill"
    assert trace_attributes["student_model_variant_id"] == request.student.id
    assert trace_attributes["teacher_model_variant_id"] == request.teacher.id
    assert trace_attributes["optimizer_step"] == 3
    assert trace_attributes["scored_token_count"] == 3
    assert isinstance(trace_attributes["distillation_batch_id"], str)
    assert isinstance(request.bridge, FakeRLBridge)
    assert request.bridge.live_observed_trace_ids == {"trace-0"}
    assert observer.events[-1].name == "distillation_batch_consumed"
    assert any(batch.values.get("train/distill/scored_tokens") == 3 for batch in observer.metrics_seen)

    with pytest.raises(ValueError, match="already been consumed"):
        rollout([[{"role": "user", "content": "What is 2 + 2?"}]], trainer, inputs=inputs)


def test_grpo_rollout_adapter_emits_population_and_throughput_evidence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    observer = Observer()
    context = _run_context(
        tmp_path.resolve(),
        observer,
        job_kind="train.grpo",
        run_id="runs/grpo-observations",
    )
    model = QWEN_35_2B
    request = GRPORequest(
        model,
        FakeRLBridge(),
        QWEN35_GRPO_SMOKE,
        FakeEnvironment(),
        _training(),
        _inference(model),
    )
    monkeypatch.setattr(
        "posttrain.train.backends.trl.online_rl.TrlPolicyGenerator",
        lambda *args: object(),
    )
    totals = RolloutUpdateTotals(context)
    rollout = _rollout_function(context, request, object(), totals)

    outputs = [
        rollout(
            [[{"role": "user", "content": "What is 2 + 2?"}]],
            SimpleNamespace(state=SimpleNamespace(global_step=3)),
            inputs=[{"example_id": "gsm8k/train/0"}],
        )
        for _ in range(3)
    ]
    per_update = [item for item in observer.metrics_seen if "train/rl/rollouts_attempted" in item.values]
    assert per_update == [], "rollout batches must not write per-update names"
    batches = [item for item in observer.metrics_seen if "train/rl/rollout_batch_seconds" in item.values]
    assert [item.attributes["rollout_batch_ordinal"] for item in batches] == [1, 2, 3]
    totals.flush(4)

    assert all(output["rollout_reward"] == [1.0] for output in outputs)
    assert observer.metrics_seen[-1].attributes["rollout_batches"] == 3
    values = observer.metrics_seen[-1].values
    assert values["train/rl/rollouts_attempted"] == 3
    assert values["train/rl/rollouts_completed"] == 3
    assert values["train/rl/rollout_selected_tokens"] == 9
    assert values["train/rl/time/rollout_seconds"] == pytest.approx(
        sum(item.values["train/rl/rollout_batch_seconds"] for item in batches)
    )
    values = observer.metrics_seen[-1].values
    assert values["train/rl/rollouts_failed"] == 0
    assert values["train/rl/rollouts_truncated"] == 0
    assert values["train/rl/rollouts_unscorable"] == 0
    assert values["train/rl/time/rollout_seconds"] > 0
    assert values["train/rl/rollout_tokens_per_second"] > 0
    assert values["train/rl/rollout_selected_token_fraction"] == 1.0
    assert observer.metrics_seen[-1].step == 4


def test_grpo_rollout_adapter_rejects_all_truncated_masked_population(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    observer = Observer()
    context = _run_context(
        tmp_path.resolve(),
        observer,
        job_kind="train.grpo",
        run_id="runs/grpo-all-truncated",
    )
    model = QWEN_35_2B
    request = GRPORequest(
        model,
        TruncatedRLBridge(),
        replace(QWEN35_GRPO_SMOKE, mask_truncated_completions=True),
        FakeEnvironment(),
        _training(),
        _inference(model),
    )
    monkeypatch.setattr(
        "posttrain.train.backends.trl.online_rl.TrlPolicyGenerator",
        lambda *args: object(),
    )

    totals = RolloutUpdateTotals(context)
    rollout = _rollout_function(context, request, object(), totals)
    with pytest.raises(RuntimeError, match="all 1 rollouts reached a truncation boundary"):
        rollout(
            [[{"role": "user", "content": "What is 2 + 2?"}]],
            SimpleNamespace(state=SimpleNamespace(global_step=0)),
            inputs=[{"example_id": "gsm8k/train/0"}],
        )
    # The trainer flushes an update's totals when it fails.
    totals.flush()

    assert observer.metrics_seen[-1].values["train/rl/rollouts_truncated"] == 1
    assert observer.traces[0].external_id == "trace-0"


def test_grpo_rollout_adapter_writes_episode_ending_counts_and_rates_once_per_update(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    observer = Observer()
    context = _run_context(
        tmp_path.resolve(),
        observer,
        job_kind="train.grpo",
        run_id="runs/grpo-episode-endings",
    )
    model = QWEN_35_2B
    request = GRPORequest(
        model,
        EndingLabelledRLBridge(endings=("reply_token_limit", "completed", "context_rejected", "completed")),
        QWEN35_GRPO_SMOKE,
        FakeEnvironment(),
        _training(),
        _inference(model),
    )
    monkeypatch.setattr(
        "posttrain.train.backends.trl.online_rl.TrlPolicyGenerator",
        lambda *args: object(),
    )
    totals = RolloutUpdateTotals(context)
    rollout = _rollout_function(context, request, object(), totals)
    for _ in range(4):
        rollout(
            [[{"role": "user", "content": "What is 2 + 2?"}]],
            SimpleNamespace(state=SimpleNamespace(global_step=3)),
            inputs=[{"example_id": "gsm8k/train/0"}],
        )
    totals.flush(4)

    values = observer.metrics_seen[-1].values
    assert values["train/rl/rollouts_ending_completed"] == 2
    assert values["train/rl/rollouts_ending_reply_token_limit"] == 1
    assert values["train/rl/rollouts_ending_context_rejected"] == 1
    assert values["train/rl/rollouts_ending_turn_limit"] == 0
    assert values["train/rl/ending_completed_rate"] == 0.5
    assert values["train/rl/ending_reply_token_limit_rate"] == 0.25
    assert values["train/rl/ending_context_rejected_rate"] == 0.25
    assert values["train/rl/ending_context_limit_reply_cut_rate"] == 0.0
    # Truncation keeps its meaning: every ending other than completed and error.
    assert values["train/rl/rollouts_truncated"] == 2


def test_grpo_actor_update_phase_starts_after_retained_rollouts_and_ends_at_optimizer_step(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    observer = Observer()
    context = _run_context(
        tmp_path.resolve(),
        observer,
        job_kind="train.grpo",
        run_id="runs/grpo-actor-update-phase",
    )
    model = QWEN_35_2B
    request = GRPORequest(
        model,
        FakeRLBridge(),
        QWEN35_GRPO_SMOKE,
        FakeEnvironment(),
        _training(),
        _inference(model),
    )
    monkeypatch.setattr(
        "posttrain.train.backends.trl.online_rl.TrlPolicyGenerator",
        lambda *args: object(),
    )
    # rollout start/end, actor start, two micro-step starts, backward end, optimizer start/end, actor end
    monotonic = iter((10.0, 12.0, 15.0, 15.0, 15.5, 17.5, 17.6, 18.0, 18.5))
    monkeypatch.setattr("posttrain.train.backends.trl.policy_telemetry.time.perf_counter", lambda: next(monotonic))
    actor_update = _ActorUpdateTelemetry(context)
    rollout = _rollout_function(context, request, object())

    rollout(
        [[{"role": "user", "content": "What is 2 + 2?"}]],
        SimpleNamespace(state=SimpleNamespace(global_step=3)),
        inputs=[{"example_id": "gsm8k/train/0"}],
    )

    phase_events = [
        (event.name, event.attributes["phase"], event.attributes.get("logical_step"))
        for event in observer.events
        if "phase" in event.attributes
    ]
    assert phase_events == [
        ("runtime_phase_started", "rollout", 4),
        ("runtime_phase_completed", "rollout", 4),
    ]

    class PreparingTrainer:
        def __init__(self) -> None:
            self.model = SimpleNamespace(training=True)
            self.state = SimpleNamespace(global_step=3)
            self.prepare_calls = 0

        def _prepare_inputs(self, generation_batch: dict[str, object]) -> dict[str, object]:
            if self.prepare_calls == 0:
                # OLMo3 may score several candidate batches inside one
                # preparation call. None of those refills is actor work.
                for _candidate_batch in range(2):
                    assert actor_update.active is False
            else:
                assert actor_update.active is True
            self.prepare_calls += 1
            return generation_batch

        def training_step(self, *args: object, **kwargs: object) -> float:
            return 0.0

    trainer = _actor_update_trainer_type(PreparingTrainer, actor_update)()
    prepared = trainer._prepare_inputs({"rollout_reward": [1.0]})
    assert prepared == {"rollout_reward": [1.0]}
    assert actor_update.active is True
    # Gradient-accumulation microbatches for the same optimizer step do not
    # create overlapping runtime phases.
    trainer._prepare_inputs({"rollout_reward": [1.0]})
    phase_events = [
        (event.name, event.attributes["phase"], event.attributes.get("logical_step"))
        for event in observer.events
        if "phase" in event.attributes
    ]
    assert phase_events[-1] == ("runtime_phase_started", "actor_update", 4)
    assert sum(event[1] == "actor_update" for event in phase_events) == 1
    assert trainer.training_step() == 0.0
    callback = _actor_update_callback_type({"TrainerCallback": object}, actor_update)()
    control = SimpleNamespace()
    assert callback.on_pre_optimizer_step(SimpleNamespace(), SimpleNamespace(), control) is control
    assert callback.on_optimizer_step(SimpleNamespace(), SimpleNamespace(), control) is control
    assert callback.on_step_end(SimpleNamespace(), SimpleNamespace(global_step=4), control) is control
    assert observer.events[-1].name == "runtime_phase_completed"
    assert observer.events[-1].attributes["phase"] == "actor_update"
    timings = {name: value for record in observer.metrics_seen[-3:] for name, value in record.values.items()}
    assert timings == {
        "train/rl/time/actor_update_seconds": 3.5,
        "train/rl/time/actor_forward_backward_seconds": 2.0,
        "train/rl/time/optimizer_step_seconds": pytest.approx(0.4),
    }
    assert {record.step for record in observer.metrics_seen[-3:]} == {4}
    assert (
        callback.on_log(
            SimpleNamespace(),
            SimpleNamespace(global_step=4),
            control,
            logs={"num_tokens": 21},
        )
        is control
    )
    assert observer.metrics_seen[-1].values == {
        "train/rl/actor_processed_tokens": 21.0,
        "train/rl/actor_tokens_per_second": 6.0,
    }
    assert observer.metrics_seen[-1].step == 4


def test_grpo_actor_update_phase_rejects_overlap_and_records_failure(tmp_path: Path) -> None:
    observer = Observer()
    context = _run_context(
        tmp_path.resolve(),
        observer,
        job_kind="train.grpo",
        run_id="runs/grpo-actor-update-failure",
    )
    actor_update = _ActorUpdateTelemetry(context)
    actor_update.start(1)

    with pytest.raises(RuntimeError, match="still active"):
        actor_update.start(2)

    actor_update.fail(ValueError("optimizer failed"))
    assert actor_update.active is False
    assert observer.events[-1].name == "runtime_phase_failed"
    assert observer.events[-1].attributes["phase"] == "actor_update"
    assert observer.events[-1].attributes["error_type"] == "ValueError"


def test_grpo_actor_throughput_aggregates_updates_between_log_records(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    observer = Observer()
    context = _run_context(
        tmp_path.resolve(),
        observer,
        job_kind="train.grpo",
        run_id="runs/grpo-actor-update-throughput",
    )
    monotonic = iter((10.0, 12.0, 20.0, 23.0))
    monkeypatch.setattr("posttrain.train.backends.trl.policy_telemetry.time.perf_counter", lambda: next(monotonic))
    actor_update = _ActorUpdateTelemetry(context)
    actor_update.start(1)
    actor_update.complete(1)
    actor_update.start(2)
    actor_update.complete(2)

    callback = _actor_update_callback_type({"TrainerCallback": object}, actor_update)()
    callback.on_log(
        SimpleNamespace(),
        SimpleNamespace(global_step=2),
        SimpleNamespace(),
        logs={"num_tokens": 50},
    )

    assert observer.metrics_seen[-1].values == {
        "train/rl/actor_processed_tokens": 50.0,
        "train/rl/actor_tokens_per_second": 10.0,
    }
    assert observer.metrics_seen[-1].step == 2


def test_grpo_callback_emits_normalized_names_without_trl_vocabulary(tmp_path: Path) -> None:
    observer = Observer()
    context = _run_context(
        tmp_path.resolve(),
        observer,
        job_kind="train.grpo",
        run_id="runs/grpo-normalized",
    )
    features = GRPOObservationFeatures(reference_kl_enabled=True)
    callback = callback_type(
        context,
        {"TrainerCallback": object},
        metric_normalizer=lambda step, native: (
            normalize_grpo_metrics(
                backend="trl",
                step=step,
                native=native,
                features=features,
            ).metrics
        ),
    )()

    callback.on_log(
        SimpleNamespace(max_grad_norm=1.0),
        SimpleNamespace(global_step=4),
        SimpleNamespace(),
        logs={"reward": 0.5, "reward_std": 0.25, "kl": 0.01},
    )

    values = observer.metrics_seen[-1].values
    assert values["train/rl/reward_mean"] == 0.5
    assert values["train/rl/reward_std"] == 0.25
    assert values["train/rl/kl"] == 0.01
    assert "train/reward" not in values


def test_trl_callback_retains_finite_values_before_non_finite_metric(tmp_path: Path) -> None:
    observer = Observer()
    context = _run_context(
        tmp_path.resolve(),
        observer,
        job_kind="train.distill",
        run_id="runs/distill-non-finite",
    )
    callback = callback_type(context, {"TrainerCallback": object})()

    with pytest.raises(FloatingPointError, match="grad_norm=nan"):
        callback.on_log(
            SimpleNamespace(max_grad_norm=1.0),
            SimpleNamespace(global_step=4),
            SimpleNamespace(),
            logs={"loss": 0.25, "grad_norm": float("nan")},
        )

    assert observer.metrics_seen[-1].values == {"train/loss": 0.25}
    assert observer.events[-1].name == "training_non_finite_metric"
    assert {
        "metric": "grad_norm",
        "value_class": "nan",
        "global_step": 4,
    }.items() <= observer.events[-1].attributes.items()


def test_live_trl_metrics_keep_retained_reward_signal_and_delegate_step_time() -> None:
    values = _normalize_live_grpo_metrics(
        4,
        {
            "reward": 0.5,
            "reward_std": 0.25,
            "frac_reward_zero_std": 0.125,
            "step_time": 12.0,
        },
        GRPOObservationFeatures(),
    )

    assert values["train/rl/reward_mean"] == 0.5
    assert values["train/rl/reward_std"] == 0.25
    assert values["train/rl/group_zero_variance_fraction"] == 0.125
    assert "train/step_time_seconds" not in values


def test_grpo_backend_configures_one_generation_schedule_control(tmp_path: Path) -> None:
    model = QWEN_35_2B
    request = GRPORequest(
        model,
        FakeRLBridge(),
        QWEN35_GRPO_SMOKE,
        FakeEnvironment(),
        _training(),
        _inference(model),
    )

    arguments = _grpo_arguments(request, tmp_path, {"enable_thinking": False})

    assert arguments["generation_batch_size"] == 2
    assert "steps_per_generation" not in arguments
    assert arguments["max_completion_length"] == 384
    assert arguments["use_vllm"] is True
    assert arguments["vllm_mode"] == "colocate"
    assert arguments["vllm_enable_sleep_mode"] is True
    assert arguments["vllm_max_model_length"] == 640
    assert arguments["vllm_weight_name_prefix"] == "language_model."
    assert arguments["vllm_weight_sync_mode"] == "lora"
    assert arguments["vllm_importance_sampling_mode"] == "sequence_truncate"
    assert arguments["vllm_importance_sampling_clip_min"] == 0.1
    assert arguments["vllm_importance_sampling_clip_max"] == 3.0
    assert arguments["vllm_engine_kwargs"] == {
        "revision": request.policy.base.revision,
        "language_model_only": True,
        "skip_mm_profiling": True,
        "enforce_eager": True,
        "kv_cache_memory_bytes": 64 * 1024 * 1024,
    }
    assert arguments["vllm_speculative_config"] is None

    sampled_request = replace(
        request,
        inference=replace(
            request.inference,
            sampling={
                "max_tokens": 384,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "repetition_penalty": 1.1,
                "presence_penalty": 1.5,
            },
        ),
    )
    sampled_arguments = _grpo_arguments(sampled_request, tmp_path, {"enable_thinking": True})
    assert sampled_arguments["temperature"] == 1.0
    assert sampled_arguments["top_p"] == 0.95
    assert sampled_arguments["top_k"] == 20
    assert sampled_arguments["min_p"] == 0.0
    assert sampled_arguments["repetition_penalty"] == 1.1
    assert sampled_arguments["generation_kwargs"] == {"presence_penalty": 1.5}
    assert sampled_arguments["chat_template_kwargs"] == {"enable_thinking": True}

    multi_prompt_settings = replace(
        QWEN35_GRPO_SMOKE,
        loop=replace(QWEN35_GRPO_SMOKE.loop, per_device_batch_size=16),
        num_prompts_per_step=2,
        num_generations=8,
    )
    multi_prompt_request = GRPORequest(
        model,
        FakeRLBridge(),
        multi_prompt_settings,
        FakeEnvironment(),
        replace(_training(), runtime=TrainingRuntime(global_batch_size=16)),
        _inference(model),
    )
    multi_prompt_arguments = _grpo_arguments(
        multi_prompt_request,
        tmp_path,
        {"enable_thinking": False},
    )
    assert multi_prompt_arguments["generation_batch_size"] == 16

    optimized_training = replace(
        _training(),
        runtime=TrainingRuntime(global_batch_size=2),
        backend_options={
            "use_liger_kernel": True,
            "liger_loss_compiled": False,
            "logits_chunk_size": 128,
            "vllm_policy_parity_max_mean_logp_delta": 0.075,
            "vllm_policy_parity_max_sequence_tokens": 4096,
            "gradient_checkpointing_min_tokens": 14336,
            "compile_decoder_layers": True,
            "importance_sampling_from_training_logps": True,
        },
    )
    optimized_request = replace(request, training=optimized_training)
    optimized_arguments = _grpo_arguments(
        optimized_request,
        tmp_path,
        {"enable_thinking": False},
    )
    assert optimized_arguments["use_liger_kernel"] is True
    assert "logits_chunk_size" not in optimized_arguments  # TRL 1.20 ignores it
    assert optimized_arguments["vllm_policy_parity_max_mean_logp_delta"] == 0.075
    assert optimized_arguments["vllm_policy_parity_max_sequence_tokens"] == 4096
    assert optimized_arguments["gradient_checkpointing_min_tokens"] == 14336
    assert optimized_arguments["compile_decoder_layers"] is True
    assert optimized_arguments["vllm_importance_sampling_from_training_logps"] is True
    assert _grpo_runtime_attributes(optimized_request)["gradient_checkpointing_min_tokens"] == 14336
    trainer = SimpleNamespace(liger_loss=SimpleNamespace(compiled=True))
    _configure_liger_loss(trainer, optimized_request)
    assert trainer.liger_loss.compiled is False
    assert _grpo_runtime_attributes(optimized_request)["liger_loss_compiled"] is False
    assert _grpo_runtime_attributes(optimized_request)["vllm_policy_parity_max_mean_logp_delta"] == 0.075
    assert _grpo_runtime_attributes(optimized_request)["vllm_policy_parity_max_sequence_tokens"] == 4096
    invalid_liger_request = replace(
        request,
        training=replace(
            _training(),
            backend_options={"use_liger_kernel": False, "liger_loss_compiled": False},
        ),
    )
    with pytest.raises(ValueError, match="requires use_liger_kernel=true"):
        _grpo_arguments(invalid_liger_request, tmp_path, {"enable_thinking": False})

    invalid_parity_request = replace(
        request,
        training=replace(_training(), backend_options={"vllm_policy_parity_max_mean_logp_delta": 0.0}),
    )
    with pytest.raises(ValueError, match="policy parity limit must be a finite positive number"):
        _grpo_arguments(invalid_parity_request, tmp_path, {"enable_thinking": False})

    invalid_parity_sequence_request = replace(
        request,
        training=replace(_training(), backend_options={"vllm_policy_parity_max_sequence_tokens": 1}),
    )
    with pytest.raises(ValueError, match="policy parity sequence limit must be an integer greater than one"):
        _grpo_arguments(invalid_parity_sequence_request, tmp_path, {"enable_thinking": False})

    mtp_request = GRPORequest(
        model,
        FakeRLBridge(),
        QWEN35_GRPO_MTP_SMOKE,
        FakeEnvironment(),
        _training(),
        _inference(model, max_model_len=1_024, max_tokens=512, speculative=True),
    )
    mtp_arguments = _grpo_arguments(mtp_request, tmp_path, {"enable_thinking": False})
    assert mtp_arguments["vllm_speculative_config"] == {
        "method": "mtp",
        "num_speculative_tokens": 1,
    }
    assert mtp_arguments["vllm_engine_kwargs"]["disable_log_stats"] is False

    uno_engine = dict(request.inference.engine)
    uno_engine["speculative_config"] = {"method": "uno", "num_speculative_tokens": 8}
    uno_request = replace(request, inference=replace(request.inference, engine=uno_engine))
    with pytest.raises(ValueError, match="Uno speculative rollout was removed"):
        _grpo_arguments(uno_request, tmp_path, {"enable_thinking": False})

    turboquant_request = replace(request, inference=_inference(model, kv_cache_dtype="turboquant_k8v4"))
    turboquant_arguments = _grpo_arguments(turboquant_request, tmp_path, {"enable_thinking": False})
    assert turboquant_arguments["vllm_engine_kwargs"]["kv_cache_dtype"] == "turboquant_k8v4"
    assert turboquant_arguments["vllm_engine_kwargs"]["dtype"] == "float16"

    dapo_request = replace(
        request,
        settings=replace(
            request.settings,
            algorithm="dapo",
            advantage_scaling="none",
            dynamic_sampling=DynamicGroupSampling(max_candidate_batches=4),
            overlong_buffer_tokens=64,
        ),
    )
    dapo_arguments = _grpo_arguments(dapo_request, tmp_path, {"enable_thinking": False})
    assert dapo_arguments["loss_type"] == "dapo"
    assert dapo_arguments["scale_rewards"] == "none"
    assert _grpo_runtime_attributes(dapo_request)["advantage_scaling"] == "none"
    assert dapo_arguments["epsilon"] == 0.2
    assert dapo_arguments["epsilon_high"] == 0.28
    assert dapo_arguments["dynamic_sampling"] is True
    assert dapo_arguments["dynamic_sampling_max_batches"] == 4
    assert dapo_arguments["mask_truncated_completions"] is False

    olmo3_request = replace(
        request,
        settings=replace(
            request.settings,
            algorithm="olmo3",
            advantage_scaling="none",
            importance_sampling_mode="token_truncate",
            importance_sampling_clip_min=None,
            importance_sampling_clip_max=2.0,
            active_sampling=ActiveGroupSampling(max_candidate_batches=6),
        ),
    )
    olmo3_arguments = _grpo_arguments(olmo3_request, tmp_path, {"enable_thinking": False})
    for invariant in (
        "beta",
        "loss_type",
        "epsilon",
        "epsilon_high",
        "scale_rewards",
        "dynamic_sampling",
        "importance_sampling_level",
        "use_vllm",
        "vllm_importance_sampling_correction",
        "vllm_importance_sampling_mode",
        "vllm_importance_sampling_clip_min",
        "vllm_importance_sampling_clip_max",
    ):
        assert invariant not in olmo3_arguments
    assert olmo3_arguments["active_sampling_max_batches"] == 6
    assert _grpo_runtime_attributes(olmo3_request)["active_sampling"] is True

    @dataclass
    class FixedRecipeConfig:
        # Mirrors Olmo3GRPOConfig: beta is a fixed field the constructor rejects.
        output_dir: str
        beta: float = field(default=0.0, init=False)

    kl_request = replace(olmo3_request, settings=replace(olmo3_request.settings, beta=0.005))
    assert _trainer_arguments(FixedRecipeConfig, {"output_dir": "x"}, kl_request).beta == 0.005
    assert _trainer_arguments(FixedRecipeConfig, {"output_dir": "x"}, olmo3_request).beta == 0.0

    adaptive_olmo3_request = replace(
        olmo3_request,
        settings=replace(
            olmo3_request.settings,
            adaptive_curriculum=AdaptiveCurriculum("domain"),
        ),
    )
    assert (
        _grpo_runtime_attributes(adaptive_olmo3_request)["adaptive_curriculum_sampling_mode"]
        == "active_sampling_refill"
    )

    adaptive_grpo_request = replace(
        request,
        settings=replace(
            request.settings,
            adaptive_curriculum=AdaptiveCurriculum("domain"),
        ),
    )
    assert _grpo_runtime_attributes(adaptive_grpo_request)["adaptive_curriculum_sampling_mode"] == "initial_batch"

    shuffled_request = replace(olmo3_request, settings=replace(olmo3_request.settings, shuffle_prompts=True))
    shuffled_arguments = _grpo_arguments(shuffled_request, tmp_path, {"enable_thinking": False})
    assert shuffled_arguments["shuffle_dataset"] is True
    assert _grpo_runtime_attributes(shuffled_request)["shuffle_prompts"] is True


def test_olmo3_settings_reject_recipe_drift() -> None:
    settings = GRPOSettings(
        "tests/olmo3",
        TrainingLoop(max_steps=1, per_device_batch_size=2),
        algorithm="olmo3",
        advantage_scaling="none",
        importance_sampling_mode="token_truncate",
        importance_sampling_clip_min=None,
        importance_sampling_clip_max=2.0,
        active_sampling=ActiveGroupSampling(max_candidate_batches=4),
    )

    assert settings.resolved_clip_epsilon_high == 0.272
    assert replace(settings, beta=0.01).beta == 0.01
    with pytest.raises(ValueError, match="requires fixed settings: clip_epsilon_low"):
        replace(settings, clip_epsilon_low=0.1)
    with pytest.raises(ValueError, match="requires active group sampling"):
        replace(settings, active_sampling=None)


def test_catalog_decodes_seeded_grpo_prompt_shuffle() -> None:
    settings = decode_training_selection(
        CatalogRef("training", "tests/grpo-shuffled"),
        {
            "selection_type": "grpo-settings",
            "id": "tests/grpo-shuffled",
            "loop": {"max_steps": 1, "per_device_batch_size": 2},
            "num_prompts_per_step": 1,
            "num_generations": 2,
            "shuffle_prompts": True,
        },
        {},
    )

    assert isinstance(settings, GRPOSettings)
    assert settings.shuffle_prompts is True


@pytest.mark.parametrize(
    ("selection_type", "selection_id", "extra", "settings_type"),
    [
        ("sampo-settings", "tests/sampo-shuffled", {}, SAMPOSettings),
        (
            "gdpo-settings",
            "tests/gdpo-shuffled",
            {"component_names": ["outcome"], "component_weights": [1.0]},
            GDPOSettings,
        ),
        ("capo-settings", "tests/capo-shuffled", {}, CAPOSettings),
    ],
)
def test_catalog_decodes_prompt_shuffle_for_all_policy_algorithms(
    selection_type: str,
    selection_id: str,
    extra: dict[str, object],
    settings_type: type[SAMPOSettings | GDPOSettings | CAPOSettings],
) -> None:
    settings = decode_training_selection(
        CatalogRef("training", selection_id),
        {
            "selection_type": selection_type,
            "id": selection_id,
            "loop": {"max_steps": 1, "per_device_batch_size": 2},
            "num_prompts_per_step": 1,
            "num_generations": 2,
            "shuffle_prompts": True,
            **extra,
        },
        {},
    )

    assert isinstance(settings, settings_type)
    assert settings.shuffle_prompts is True


def test_grpo_runtime_event_attributes_describe_selected_acceleration_without_claiming_results() -> None:
    model = QWEN_35_2B
    request = GRPORequest(
        model,
        FakeRLBridge(),
        QWEN35_GRPO_MTP_SMOKE,
        FakeEnvironment(),
        _training(),
        _inference(
            model,
            max_model_len=1_024,
            max_tokens=512,
            speculative=True,
            kv_cache_dtype="turboquant_k8v4",
        ),
    )

    attributes = _grpo_runtime_attributes(request)

    assert attributes["training_backend"] == "trl"
    assert attributes["speculative_method"] == "mtp"
    assert attributes["num_speculative_tokens"] == 1
    assert attributes["kv_cache_dtype"] == "turboquant_k8v4"
    assert attributes["rollout_sleep_during_optimization"] is True
    assert attributes["rollout_gpu_memory_utilization"] == 0.2
    assert attributes["rollout_reasoning_mode"] == "off"
    assert attributes["rollout_temperature"] == 0.8
    assert attributes["rollout_top_p"] == 1.0
    assert attributes["rollout_top_k"] == 0
    assert attributes["rollout_presence_penalty"] == 0.0
    assert not any("accept" in key or "usage" in key for key in attributes)


def test_grpo_request_requires_engine_window_to_cover_declared_generation_bounds() -> None:
    model = QWEN_35_2B
    with pytest.raises(ValueError, match="model length must cover"):
        GRPORequest(
            model,
            FakeRLBridge(),
            QWEN35_GRPO_SMOKE,
            FakeEnvironment(),
            _training(),
            _inference(model, max_model_len=512),
        )

    with pytest.raises(ValueError, match="max_tokens must equal"):
        GRPORequest(
            model,
            FakeRLBridge(),
            QWEN35_GRPO_SMOKE,
            FakeEnvironment(),
            _training(),
            replace(_inference(model), sampling={"max_tokens": 128, "temperature": 1.0}),
        )


def test_grpo_settings_use_effective_batch_across_gradient_accumulation() -> None:
    settings = GRPOSettings(
        "qwen3.5/grpo-accumulation-test@1",
        TrainingLoop(max_steps=1, per_device_batch_size=1, gradient_accumulation_steps=2),
        num_prompts_per_step=1,
        num_generations=2,
    )

    assert settings.loop.per_device_batch_size == 1
    assert settings.loop.gradient_accumulation_steps == 2


def test_olmo3_active_sampling_accepts_complete_group_refills() -> None:
    settings = GRPOSettings(
        "qwen3.5/olmo-active-refill-test@1",
        TrainingLoop(max_steps=1, per_device_batch_size=1, gradient_accumulation_steps=32),
        num_prompts_per_step=8,
        num_generations=4,
        algorithm="olmo3",
        advantage_scaling="none",
        clip_epsilon_high=0.272,
        importance_sampling_mode="token_truncate",
        importance_sampling_clip_min=None,
        importance_sampling_clip_max=2.0,
        active_sampling=ActiveGroupSampling(max_candidate_batches=10),
    )
    refill = [example for name in ("a", "b", "c") for example in (name,) * 4]

    _validate_group_relative_examples(settings, refill)

    with pytest.raises(ValueError, match="complete prompt groups"):
        _validate_group_relative_examples(settings, refill[:-1])


def test_ordinary_grpo_still_requires_the_complete_logical_batch() -> None:
    settings = GRPOSettings(
        "qwen3.5/grpo-complete-batch-test@1",
        TrainingLoop(max_steps=1, per_device_batch_size=1, gradient_accumulation_steps=32),
        num_prompts_per_step=8,
        num_generations=4,
    )
    refill = [example for name in ("a", "b", "c") for example in (name,) * 4]

    with pytest.raises(ValueError, match="complete logical batch"):
        _validate_group_relative_examples(settings, refill)


def test_gdpo_requires_a_complete_batch_without_active_sampling() -> None:
    settings = GDPOSettings(
        id="qwen3.5/gdpo-complete-batch-test@1",
        loop=TrainingLoop(max_steps=1, per_device_batch_size=1, gradient_accumulation_steps=32),
        num_prompts_per_step=8,
        num_generations=4,
        component_names=("outcome", "quality"),
        component_weights=(0.8, 0.2),
    )
    complete = [example for name in tuple("abcdefgh") for example in (name,) * 4]

    _validate_group_relative_examples(settings, complete)

    with pytest.raises(ValueError, match="complete logical batch"):
        _validate_group_relative_examples(settings, complete[:-4])


def test_algorithm_settings_reject_embedded_backend_and_update_knobs() -> None:
    with pytest.raises(TypeError):
        SFTSettings(
            "qwen3.5-2b/invalid-v1",
            TrainingLoop(max_steps=1),
            qlora=QLoRAUpdate(),  # type: ignore[call-arg]
        )


def test_composed_grpo_preflight_rejects_renderer_quantization_and_topology_mismatches() -> None:
    model = QWEN_35_2B
    base = _inference(model)
    common = (model, FakeRLBridge(), QWEN35_GRPO_SMOKE, FakeEnvironment())

    with pytest.raises(ValueError, match="inference renderer"):
        GRPORequest(*common, _training(), replace(base, renderer="wrong-renderer"))

    plan = QuantizationPlan(
        "quantization/qwen-awq@1",
        "1",
        "awq",
        "awq-v1",
        "a" * 64,
        "int4-group128",
    )
    with pytest.raises(ValueError, match="quantization mode"):
        GRPORequest(
            *common,
            _training(),
            replace(base, engine={**base.engine, "quantization_plan_id": "quantization/other@1"}),
            plan,
        )

    oversized = replace(
        _training(),
        parallelism=TrainingParallelism(tensor_parallel_size=2),
    )
    with pytest.raises(ValueError, match="does not fit"):
        GRPORequest(*common, oversized, base)


def test_trl_rollout_adapter_preserves_identity_rewards_masks_and_native_traces(monkeypatch, tmp_path: Path) -> None:
    observer = Observer()
    context = _context(tmp_path.resolve(), observer)
    request = GRPORequest(
        (model := QWEN_35_2B),
        FakeRLBridge(),
        QWEN35_GRPO_SMOKE,
        FakeEnvironment(),
        _training(),
        _inference(model),
    )
    monkeypatch.setattr(
        "posttrain.train.backends.trl.online_rl.TrlPolicyGenerator",
        lambda *args: object(),
    )

    rollout = _rollout_function(context, request, object())
    output = rollout(
        [[{"role": "user", "content": "What is 2 + 2?"}]],
        SimpleNamespace(state=SimpleNamespace(global_step=3)),
        inputs=[{"example_id": "gsm8k/train/0"}],
    )

    assert output["rollout_reward"] == [1.0]
    assert output["prompt_ids"] == [[1, 2]]
    assert output["completion_ids"] == [[10, 11, 12]]
    assert output["env_mask"] == [[True, True, True]]
    assert output["is_truncated"] == [False]
    assert observer.traces[0].external_id == "trace-0"
    assert observer.traces[0].payload["example_id"] == "gsm8k/train/0"
    assert observer.traces[0].payload["step"] == 4
    assert observer.traces[0].attributes["technique"] == "grpo"
    assert observer.traces[0].attributes["model_variant_id"] == QWEN_35_2B.id
    assert observer.traces[0].attributes["optimizer_step"] == 4
    assert observer.traces[0].attributes["rollout_batch_ordinal"] == 1
    assert observer.traces[0].facts[0].measures["model_output_tokens"] == 3

    rollout(
        [[{"role": "user", "content": "What is 2 + 2?"}]],
        SimpleNamespace(state=SimpleNamespace(global_step=3)),
        inputs=[{"example_id": "gsm8k/train/0"}],
    )
    rollout(
        [[{"role": "user", "content": "What is 2 + 2?"}]],
        SimpleNamespace(state=SimpleNamespace(global_step=4)),
        inputs=[{"example_id": "gsm8k/train/0"}],
    )
    assert [
        (trace.attributes["optimizer_step"], trace.attributes["rollout_batch_ordinal"]) for trace in observer.traces
    ] == [(4, 1), (4, 2), (5, 1)]
    assert all("reward" not in metric for batch in observer.metrics_seen for metric in batch.values)


def test_preference_contract_rejects_unordered_or_identical_pairs() -> None:
    with pytest.raises(ValueError, match="strictly greater"):
        PreferenceExample(
            "bad",
            ({"role": "user", "content": "p"},),
            ({"role": "assistant", "content": "yes"},),
            ({"role": "assistant", "content": "no"},),
            0.0,
            1.0,
        )
    with pytest.raises(ValueError, match="must differ"):
        PreferenceExample(
            "bad",
            ({"role": "user", "content": "p"},),
            ({"role": "assistant", "content": "same"},),
            ({"role": "assistant", "content": "same"},),
            1.0,
            0.0,
        )


def test_trl_olmo3_config_still_fixes_beta() -> None:
    """Olmo3GRPOConfig rejects beta; `_trainer_arguments` must apply the selected KL penalty."""

    import dataclasses

    olmo3_config = pytest.importorskip("trl.trainer.olmo3_grpo_config").Olmo3GRPOConfig
    beta = {item.name: item for item in dataclasses.fields(olmo3_config)}["beta"]
    assert beta.init is False


def _olmo3_oversampled_settings() -> GRPOSettings:
    # Run q0412-oversample-qwen08b-r1: 4 prompt groups x 8 generations, oversample 1, oversample_refill 1.
    return GRPOSettings(
        "qwen3.5/olmo3-oversample-test@1",
        TrainingLoop(max_steps=1, per_device_batch_size=1, gradient_accumulation_steps=32),
        num_prompts_per_step=4,
        num_generations=8,
        max_completion_length=384,
        algorithm="olmo3",
        advantage_scaling="none",
        clip_epsilon_high=0.272,
        importance_sampling_mode="token_truncate",
        importance_sampling_clip_min=None,
        importance_sampling_clip_max=2.0,
        active_sampling=ActiveGroupSampling(max_candidate_batches=3, oversample=1, oversample_refill=1),
    )


def _rows(groups: str, generations: int) -> list[dict[str, str]]:
    return [{"example_id": f"gsm8k/train/{name}"} for name in groups for _ in range(generations)]


def test_trl_rollout_accepts_an_oversampled_first_round_and_refill(monkeypatch, tmp_path: Path) -> None:
    """Every oversampled run died in its first rollout: the 40-row first round exceeded 4 x 8."""

    observer = Observer()
    context = _context(tmp_path.resolve(), observer)
    model = QWEN_35_2B
    request = GRPORequest(
        model,
        FakeRLBridge(),
        _olmo3_oversampled_settings(),
        FakeEnvironment(),
        replace(_training(update=LoRAUpdate()), runtime=TrainingRuntime(global_batch_size=32)),
        _inference(model),
    )
    monkeypatch.setattr("posttrain.train.backends.trl.online_rl.TrlPolicyGenerator", lambda *args: object())
    # A real TRL trainer exposes Accelerator, which selects complete-group identities and validation.
    trainer = SimpleNamespace(state=SimpleNamespace(global_step=0), accelerator=SimpleNamespace(process_index=0))
    rollout = _rollout_function(context, request, object())

    first = _rows("abcde", 8)  # (4 + oversample 1) x 8 = 40 rows
    output = rollout([[{"role": "user", "content": "q"}]] * len(first), trainer, inputs=first)
    assert len(output["rollout_reward"]) == 40
    refill = _rows("fg", 8)  # two missing groups + oversample_refill 1, cut by TRL to what remains
    assert (
        len(rollout([[{"role": "user", "content": "q"}]] * len(refill), trainer, inputs=refill)["rollout_reward"]) == 16
    )

    too_large = _rows("abcdef", 8)  # 48 rows: more than any round can hold
    with pytest.raises(ValueError, match=r"at most 40 rows \(\(prompts \+ oversample\) x generations\); got 48"):
        rollout([[{"role": "user", "content": "q"}]] * len(too_large), trainer, inputs=too_large)


@dataclass
class TurnRLBridge(FakeRLBridge):
    """Multi-turn rollouts with reward spread, as SAMPO's hierarchical advantages need."""

    async def run(self, batch, generator) -> tuple[EnvironmentRollout, ...]:
        rollouts = await super().run(batch, generator)
        return tuple(
            replace(rollout, reward=float(index % 2), turns=(AgenticTurn(0, 3, "observation", None),))
            for index, rollout in enumerate(rollouts)
        )


def test_trl_sampo_rollout_accepts_an_oversampled_first_round_and_refill(monkeypatch, tmp_path: Path) -> None:
    observer = Observer()
    context = _context(tmp_path.resolve(), observer)
    model = QWEN_35_2B
    settings = SAMPOSettings(
        "qwen3.5/sampo-oversample-test@1",
        TrainingLoop(max_steps=1, max_length=640, per_device_batch_size=1, gradient_accumulation_steps=32),
        num_prompts_per_step=4,
        num_generations=8,
        max_completion_length=384,
        active_sampling=ActiveGroupSampling(max_candidate_batches=3, oversample=1, oversample_refill=1),
    )
    request = SAMPORequest(
        model,
        TurnRLBridge(),
        settings,
        FakeEnvironment(),
        replace(_training(update=LoRAUpdate()), runtime=TrainingRuntime(global_batch_size=32)),
        _inference(model),
    )
    monkeypatch.setattr("posttrain.train.backends.trl.online_rl.TrlPolicyGenerator", lambda *args: object())
    trainer = SimpleNamespace(state=SimpleNamespace(global_step=0), accelerator=SimpleNamespace(process_index=0))
    rollout = _rollout_function(context, request, object())

    first = _rows("abcde", 8)
    assert len(rollout([[{"role": "user", "content": "q"}]] * 40, trainer, inputs=first)["rollout_reward"]) == 40
    refill = _rows("fg", 8)
    assert len(rollout([[{"role": "user", "content": "q"}]] * 16, trainer, inputs=refill)["rollout_reward"]) == 16
    with pytest.raises(ValueError, match="at most 40 rows"):
        rollout([[{"role": "user", "content": "q"}]] * 48, trainer, inputs=_rows("abcdef", 8))


def _opd_rollout(
    *,
    prompt_length: int = 2,
    mask: tuple[bool, ...],
    turns: tuple[tuple[int, int], ...] = (),
) -> EnvironmentRollout:
    from posttrain.train.online_rl import AgenticTurn

    return EnvironmentRollout(
        example_id="gsm8k/train/0",
        prompt_ids=tuple(range(1, prompt_length + 1)),
        completion_ids=tuple(range(100, 100 + len(mask))),
        sampling_logprobs=(-0.1,) * len(mask),
        env_mask=mask,
        reward=1.0,
        is_truncated=False,
        trace=TraceObservation("test", "trace-long", {"example_id": "gsm8k/train/0"}),
        turns=tuple(AgenticTurn(start, end, f"state-{start}") for start, end in turns),
    )


def test_bounded_opd_rollout_keeps_a_rollout_that_fits() -> None:
    rollout = _opd_rollout(mask=(True,) * 6)

    assert _bounded_opd_rollout(rollout, completion_limit=6, sequence_limit=8) is rollout


def test_bounded_opd_rollout_cuts_at_the_completion_limit_and_keeps_tokens_aligned() -> None:
    rollout = _opd_rollout(mask=(True,) * 10, turns=((0, 4), (4, 10)))

    bounded = _bounded_opd_rollout(rollout, completion_limit=6, sequence_limit=100)

    assert bounded.completion_ids == rollout.completion_ids[:6]
    assert len(bounded.sampling_logprobs) == len(bounded.env_mask) == 6
    assert bounded.is_truncated
    assert [(turn.completion_start, turn.completion_end) for turn in bounded.turns] == [(0, 4)]
    assert bounded.trace.external_id == rollout.trace.external_id
    assert bounded.trace.attributes["original_completion_token_count"] == 10
    assert bounded.trace.attributes["completion_token_count"] == 6
    assert bounded.trace.attributes["is_truncated"] is True


def test_bounded_opd_rollout_never_ends_inside_environment_text() -> None:
    # Two sampled turns around four tool-output tokens; the limit lands inside the tool output.
    mask = (True, True, True, False, False, False, False, True, True, True)
    rollout = _opd_rollout(mask=mask, turns=((0, 3), (7, 10)))

    bounded = _bounded_opd_rollout(rollout, completion_limit=6, sequence_limit=100)

    assert bounded.env_mask == (True, True, True)
    assert bounded.completion_ids == rollout.completion_ids[:3]
    assert [(turn.completion_start, turn.completion_end) for turn in bounded.turns] == [(0, 3)]
    assert bounded.trace.attributes["completion_token_count"] == 3


def test_bounded_opd_rollout_recounts_the_selected_tokens_it_keeps() -> None:
    # The bridge records the selected-token count on the trace; a cut must not leave the pre-cut count.
    mask = (True, True, True, False, False, False, False, True, True, True)
    rollout = replace(
        _opd_rollout(mask=mask, turns=((0, 3), (7, 10))),
        trace=TraceObservation(
            "test",
            "trace-long",
            {"example_id": "gsm8k/train/0"},
            attributes={"completion_token_count": 10, "selected_token_count": 6},
        ),
    )

    bounded = _bounded_opd_rollout(rollout, completion_limit=9, sequence_limit=100)

    assert bounded.trace.attributes["completion_token_count"] == 9
    assert bounded.trace.attributes["selected_token_count"] == 5


def test_bounded_opd_rollout_drops_credit_that_points_past_the_cut() -> None:
    from posttrain.train.reward_evidence import AssignedCredit, AssignedCreditEvidence, CreditAttempt

    credit = AssignedCredit(
        assignment_id="assignment",
        contribution_id="contribution",
        rule_digest="rule",
        attempt_id="attempt",
        channel="quality",
        semantics="outcome",
        branch_digest="branch",
        status="valid",
        alignment="exact",
        allocation="broadcast",
        value=1.0,
        weight=1.0,
        signal_digest="signal",
        units="reward",
        transformation="identity",
        parent_assessment_ids=("assessment",),
        attribution=None,
        recipient_kind="turn",
        recipient_id="turn-2",
        source_snapshot_id="snapshot",
        recipient_trace_id=None,
        intervals=((6, 9),),
    )
    attempt = CreditAttempt("assignment", "rule", "invocation", "attempt", "complete", 1, 0)
    evidence = AssignedCreditEvidence((attempt,), (credit,), "branch")
    rollout = replace(_opd_rollout(mask=(True,) * 10), assigned_credit=evidence)

    assert _bounded_opd_rollout(rollout, completion_limit=10, sequence_limit=100).assigned_credit is evidence
    bounded = _bounded_opd_rollout(rollout, completion_limit=5, sequence_limit=100)

    assert len(bounded.completion_ids) == 5
    assert bounded.assigned_credit == AssignedCreditEvidence()


def test_bounded_opd_rollout_respects_the_total_sequence_limit() -> None:
    rollout = _opd_rollout(prompt_length=4, mask=(True,) * 10)

    bounded = _bounded_opd_rollout(rollout, completion_limit=100, sequence_limit=8)

    assert len(bounded.completion_ids) == 4  # 8 total tokens minus the 4-token prompt


def test_bounded_opd_rollout_rejects_a_prompt_that_leaves_no_completion_room() -> None:
    with pytest.raises(ValueError, match="no completion capacity"):
        _bounded_opd_rollout(_opd_rollout(prompt_length=8, mask=(True,) * 3), completion_limit=4, sequence_limit=8)


def test_bounded_opd_rollout_rejects_a_cut_with_no_model_sampled_token() -> None:
    rollout = _opd_rollout(mask=(False, False, False, False, True, True))

    with pytest.raises(ValueError, match="retains no model-sampled tokens"):
        _bounded_opd_rollout(rollout, completion_limit=3, sequence_limit=100)


def test_distillation_hands_trl_only_the_bounded_rollout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import sys

    from posttrain.train.distillation import DistillationBatchLedger

    monkeypatch.setitem(
        sys.modules,
        "posttrain.train.backends.trl.online_rl",
        SimpleNamespace(TrlPolicyGenerator=lambda *args, **kwargs: object()),
    )
    request = _distillation_request()
    assert request.settings.max_completion_length == 384
    mask = (True,) * 300 + (False,) * 100 + (True,) * 100  # a 500-token trajectory with a tool-output span

    @dataclass
    class LongRolloutBridge(FakeRLBridge):
        async def run(self, batch, generator) -> tuple[EnvironmentRollout, ...]:
            del generator
            return tuple(
                replace(
                    _opd_rollout(mask=mask), example_id=example_id, trace=TraceObservation("test", f"trace-{n}", {})
                )
                for n, example_id in enumerate(batch.example_ids)
            )

    observer = Observer()
    run_rollouts = _distillation_rollout_function(
        _context(tmp_path, observer),
        replace(request, bridge=LongRolloutBridge()),
        tokenizer=None,
        ledger=DistillationBatchLedger("revision"),
    )

    result = run_rollouts(
        ["prompt"],
        SimpleNamespace(state=SimpleNamespace(global_step=0)),
        inputs=[{"example_id": "gsm8k/train/0"}],
    )

    assert len(result["completion_ids"][0]) == 300  # the 384-token cut falls in the tool output, so it backs up
    assert len(result["completion_loss_mask"][0]) == len(result["logprobs"][0]) == 300
    assert all(result["completion_loss_mask"][0])
    assert [m.values for m in observer.metrics_seen if "train/distill/rollouts_truncated" in m.values] == [
        {"train/distill/rollouts_truncated": 1}
    ]


def _adapter_teacher_request(
    tmp_path: Path,
    *,
    teacher_backend: str = "transformers@5.14.1",
    form: str = "adapter",
) -> OnPolicyDistillationRequest:
    request = _distillation_request()
    adapter = (tmp_path / "teacher-adapter").resolve()
    adapter.mkdir(exist_ok=True)
    teacher = replace(
        request.teacher,
        artifact=LocalArtifactRef(adapter, "a" * 64),
        form=form,  # type: ignore[arg-type]
        parent=QWEN_35_2B.id,
    )
    return replace(
        request,
        teacher=teacher,
        teacher_inference=replace(_teacher_inference(teacher), backend=teacher_backend),
    )


class _FakeAutoModel:
    calls: list[dict[str, object]] = []

    @classmethod
    def from_pretrained(cls, repo_id: str, **options: object) -> object:
        cls.calls.append({"repo_id": repo_id, **options})
        return "base-model"


class _FakePeftModel:
    calls: list[tuple[object, Path, bool]] = []

    def __init__(self) -> None:
        self.evaluating = False

    @classmethod
    def from_pretrained(cls, model: object, path: Path, *, is_trainable: bool) -> _FakePeftModel:
        cls.calls.append((model, path, is_trainable))
        return cls()

    def eval(self) -> None:
        self.evaluating = True


def _fake_framework_imports() -> dict[str, object]:
    _FakeAutoModel.calls = []
    _FakePeftModel.calls = []
    return {
        "torch": SimpleNamespace(bfloat16="bf16", float32="fp32", float16="fp16"),
        "AutoModelForCausalLM": _FakeAutoModel,
        "PeftModel": _FakePeftModel,
    }


def test_distillation_scores_with_the_pinned_base_and_the_materialized_teacher_adapter(tmp_path: Path) -> None:
    from posttrain.train.backends.trl.distillation import _colocated_teacher_model

    request = _adapter_teacher_request(tmp_path)
    adapter_path = request.teacher.artifact.path  # type: ignore[union-attr]

    teacher = _colocated_teacher_model(request, _fake_framework_imports())

    assert _FakeAutoModel.calls == [
        {
            "repo_id": QWEN_35_2B.base.repo_id,
            "revision": QWEN_35_2B.base.revision,
            "device_map": {"": 0},
            "dtype": "bf16",
            "attn_implementation": "sdpa",
            "trust_remote_code": False,
        }
    ]
    assert _FakePeftModel.calls == [("base-model", adapter_path, False)]
    assert isinstance(teacher, _FakePeftModel) and teacher.evaluating


def test_distillation_scores_with_a_hub_teacher_by_repo_id() -> None:
    from posttrain.train.backends.trl.distillation import _colocated_teacher_model

    request = _distillation_request()
    assert isinstance(request.teacher.artifact, HubModelRef)

    teacher = _colocated_teacher_model(request, _fake_framework_imports())

    assert teacher == request.teacher.artifact.repo_id
    assert _FakeAutoModel.calls == [] and _FakePeftModel.calls == []


def test_a_teacher_adapter_loads_at_the_teacher_score_dtype_not_the_students(tmp_path: Path) -> None:
    from posttrain.train.backends.trl.distillation import _colocated_teacher_model

    request = _adapter_teacher_request(tmp_path)
    teacher_inference = request.teacher_inference
    request = replace(
        request,
        teacher_inference=replace(teacher_inference, engine={**teacher_inference.engine, "dtype": "float32"}),
        training=replace(
            request.training, backend_options={**request.training.backend_options, "model_dtype": "bfloat16"}
        ),
    )

    _colocated_teacher_model(request, _fake_framework_imports())

    assert [call["dtype"] for call in _FakeAutoModel.calls] == ["fp32"]


def test_distillation_rejects_a_teacher_adapter_that_is_not_on_disk(tmp_path: Path) -> None:
    from posttrain.train.backends.trl.distillation import _colocated_teacher_model

    request = _adapter_teacher_request(tmp_path)
    request.teacher.artifact.path.rmdir()  # type: ignore[union-attr]

    with pytest.raises(FileNotFoundError, match="teacher-adapter"):
        _colocated_teacher_model(request, _fake_framework_imports())


def test_distillation_rejects_materialized_teacher_weights(tmp_path: Path) -> None:
    from posttrain.train.backends.trl.distillation import run_distillation

    request = _adapter_teacher_request(tmp_path, form="full-finetuned")

    with pytest.raises(ValueError, match="materialized PEFT adapter teacher"):
        run_distillation(_context(tmp_path, Observer()), request, tmp_path / "output")


def test_distillation_requires_in_process_scoring_for_a_teacher_adapter(tmp_path: Path) -> None:
    from posttrain.train.backends.trl.distillation import run_distillation

    request = _adapter_teacher_request(tmp_path, teacher_backend="vllm@0.25.1")

    with pytest.raises(ValueError, match="requires a transformers teacher-score binding"):
        run_distillation(_context(tmp_path, Observer()), request, tmp_path / "output")


def test_distillation_arguments_pin_the_base_revision_of_a_teacher_adapter(tmp_path: Path) -> None:
    from posttrain.train.backends.trl.distillation import _distillation_arguments

    adapter, _ = _distillation_arguments(_adapter_teacher_request(tmp_path), tmp_path / "output")
    hub_request = replace(
        _distillation_request(),
        teacher_inference=replace(_teacher_inference(_distillation_request().teacher), backend="transformers@5.14.1"),
    )
    hub, _ = _distillation_arguments(hub_request, tmp_path / "output")

    assert "teacher_model_revision" not in adapter and "teacher_model_init_kwargs" not in adapter
    assert hub["teacher_model_revision"] == QWEN_35_2B.base.revision
    assert hub["teacher_model_init_kwargs"] == {"revision": QWEN_35_2B.base.revision, "dtype": "bfloat16"}


def test_sampo_request_accepts_turn_outcomes_for_progress_anchors() -> None:
    """Progress anchors (KnowGPO) read per-turn goal and harm outcomes without goal-relative credit."""

    from posttrain.train.reward_projection import RewardComponentProjection, RewardProjection

    projection = RewardProjection(
        "progress",
        "1",
        (RewardComponentProjection("outcome", "scalar"),),
        turns_info_key="turns",
        turn_reward_key="turn_reward",
        turn_reward_includes_terminal_outcome=True,
        turn_goal_prefix="goal/",
        turn_harm_key="harm",
        scorer_digest="0" * 64,
    )
    bridge = TurnRLBridge()
    bridge.reward_projection = projection  # type: ignore[attr-defined]

    def settings(**changes):
        return SAMPOSettings(
            "qwen3.5/sampo-progress-test@1",
            TrainingLoop(max_steps=1, max_length=640, per_device_batch_size=1, gradient_accumulation_steps=32),
            num_prompts_per_step=4,
            num_generations=8,
            max_completion_length=384,
            **changes,
        )

    def request(chosen):
        return SAMPORequest(
            QWEN_35_2B,
            bridge,
            chosen,
            FakeEnvironment(),
            replace(_training(update=LoRAUpdate()), runtime=TrainingRuntime(global_batch_size=32)),
            _inference(QWEN_35_2B),
        )

    request(settings(turn_anchor="progress", turn_advantage="td"))
    with pytest.raises(ValueError, match="selected together"):
        request(settings())
