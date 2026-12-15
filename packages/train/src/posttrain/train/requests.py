"""Typed public training operation requests and composed preflight validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from posttrain.common import InferenceBinding, LocalArtifactRef, ModelVariant
from posttrain.data import PreferenceDataSource, SupervisedDataSource

from .bindings import QuantizationAwareUpdate, QuantizationPlan, TrainingBinding, validate_parameter_update
from .online_rl import EnvironmentRolloutBridge
from .profiles import (
    CAPOSettings,
    DPOSettings,
    GDPOSettings,
    GRPOSettings,
    OnPolicyDistillationSettings,
    SAMPOSettings,
    SelfDistillationSettings,
    SFTSettings,
    TrainingLoop,
)


class EnvironmentSelection(Protocol):
    @property
    def id(self) -> str: ...

    @property
    def revision(self) -> str: ...


@dataclass(frozen=True, slots=True)
class SFTRequest:
    model: ModelVariant
    data: SupervisedDataSource
    settings: SFTSettings
    training: TrainingBinding
    resume_from: LocalArtifactRef | None = None
    validation_data: SupervisedDataSource | None = None

    def __post_init__(self) -> None:
        _validate_training(self.model, self.settings.loop, self.training, None)
        _validate_trainer_offload("SFT", self.training, None)
        has_schedule = self.settings.validation is not None
        has_data = self.validation_data is not None
        if has_schedule != has_data:
            raise ValueError("SFT validation data and validation settings must be selected together")


@dataclass(frozen=True, slots=True)
class DPORequest:
    model: ModelVariant
    data: PreferenceDataSource
    settings: DPOSettings
    training: TrainingBinding
    resume_from: LocalArtifactRef | None = None

    def __post_init__(self) -> None:
        _validate_training(self.model, self.settings.loop, self.training, None)
        _validate_trainer_offload("DPO", self.training, None)


@dataclass(frozen=True, slots=True)
class GRPORequest:
    policy: ModelVariant
    bridge: EnvironmentRolloutBridge
    settings: GRPOSettings
    environment: EnvironmentSelection
    training: TrainingBinding
    inference: InferenceBinding
    quantization: QuantizationPlan | None = None
    reference: ModelVariant | None = None
    resume_from: LocalArtifactRef | None = None
    # A finished run's published adaptive-curriculum-state; warm-starts a new run's curriculum.
    curriculum_from: LocalArtifactRef | None = None

    def __post_init__(self) -> None:
        if self.curriculum_from is not None and self.settings.adaptive_curriculum is None:
            raise ValueError("curriculum warm start requires adaptive curriculum settings")
        if self.curriculum_from is not None and self.resume_from is not None:
            raise ValueError("a resumed run restores its own curriculum; do not also warm-start it")
        _validate_online_rl(
            "GRPO",
            self.policy,
            self.bridge,
            self.settings,
            self.training,
            self.inference,
            self.quantization,
        )


@dataclass(frozen=True, slots=True)
class SAMPORequest:
    policy: ModelVariant
    bridge: EnvironmentRolloutBridge
    settings: SAMPOSettings
    environment: EnvironmentSelection
    training: TrainingBinding
    inference: InferenceBinding
    quantization: QuantizationPlan | None = None
    reference: ModelVariant | None = None
    resume_from: LocalArtifactRef | None = None
    # Composition-injected process-credit provider (scorer + explicit estimator)
    # for settings.policy_updates.credit_estimator; train never imports a scorer.
    process_credit: Any = None

    def __post_init__(self) -> None:
        updates = self.settings.policy_updates
        selected = updates.credit_estimator if updates is not None else None
        if (selected is None) != (self.process_credit is None) or (
            selected is not None and getattr(self.process_credit, "estimator_id", None) != selected
        ):
            raise ValueError(
                "SAMPO process credit requires a selected credit_estimator and a matching injected provider"
            )
        projection = getattr(self.bridge, "reward_projection", None)
        selects_outcomes = getattr(projection, "turn_goal_prefix", None) is not None
        # Progress anchors (turn_anchor "progress") read the same per-turn goal and harm outcomes
        # to key their states, without goal-relative credit.
        uses_outcomes = self.settings.goal_credit != "none" or self.settings.turn_anchor == "progress"
        if uses_outcomes != selects_outcomes:
            raise ValueError(
                "SAMPO goal-relative turn credit and a reward projection with turn_goal_prefix and "
                "turn_harm_key are selected together"
            )
        if (self.settings.anchor_fallback != "none") != (getattr(projection, "turn_state_key", None) is not None):
            raise ValueError("SAMPO anchor fallback and a reward projection with turn_state_key are selected together")
        _validate_online_rl(
            "SAMPO",
            self.policy,
            self.bridge,
            self.settings,
            self.training,
            self.inference,
            self.quantization,
        )


@dataclass(frozen=True, slots=True)
class GDPORequest:
    policy: ModelVariant
    bridge: EnvironmentRolloutBridge
    settings: GDPOSettings
    environment: EnvironmentSelection
    training: TrainingBinding
    inference: InferenceBinding
    quantization: QuantizationPlan | None = None
    reference: ModelVariant | None = None
    resume_from: LocalArtifactRef | None = None

    def __post_init__(self) -> None:
        _validate_online_rl(
            "GDPO", self.policy, self.bridge, self.settings, self.training, self.inference, self.quantization
        )


@dataclass(frozen=True, slots=True)
class CAPORequest:
    policy: ModelVariant
    bridge: EnvironmentRolloutBridge
    settings: CAPOSettings
    environment: EnvironmentSelection
    training: TrainingBinding
    inference: InferenceBinding
    quantization: QuantizationPlan | None = None
    reference: ModelVariant | None = None
    resume_from: LocalArtifactRef | None = None

    def __post_init__(self) -> None:
        _validate_online_rl(
            "CAPO", self.policy, self.bridge, self.settings, self.training, self.inference, self.quantization
        )


def _validate_online_rl(
    technique: str,
    policy: ModelVariant,
    bridge: EnvironmentRolloutBridge,
    settings: GRPOSettings | SAMPOSettings | GDPOSettings | CAPOSettings,
    training: TrainingBinding,
    inference: InferenceBinding,
    quantization: QuantizationPlan | None,
) -> None:
    if not bridge.dataset.examples:
        raise ValueError(f"{technique} requires at least one rollout example")
    if inference.model.id != policy.id:
        raise ValueError(f"{technique} inference binding must select the policy model variant")
    if inference.renderer != policy.renderer_contract:
        raise ValueError(f"{technique} inference renderer is incompatible with the policy model")
    if "rollout" not in inference.purpose:
        raise ValueError(f"{technique} inference binding must declare the rollout purpose")
    _validate_training(policy, settings.loop, training, quantization)
    _validate_trainer_offload(technique, training, inference, batch_requests=True)
    sequence_length = settings.max_prompt_length + settings.max_completion_length
    _validate_sequence_length(sequence_length, training)
    engine_limit = inference.engine.get("max_model_len")
    if isinstance(engine_limit, int) and sequence_length > engine_limit:
        raise ValueError("rollout model length must cover prompt and completion limits")
    _validate_rollout_max_tokens(inference, settings.max_completion_length)
    if settings.policy_updates is not None:
        problem = _resolved_selection_problem(technique, settings, training, inference)
        if problem is not None:
            # Catalog support must never silently fall through to the legacy trainer.
            raise ValueError(problem)
    expected_batch = settings.num_prompts_per_step * settings.num_generations
    if isinstance(settings, GDPOSettings | CAPOSettings) and training.backend.split("@", 1)[0] == "trl":
        world_size = training.target.placement.get("world_size", 1)
        if type(world_size) is not int or world_size < 1:
            raise ValueError("structured TRL requires an explicit positive world size")
        if (
            settings.loop.per_device_batch_size * settings.loop.gradient_accumulation_steps * world_size
            != expected_batch
        ):
            raise ValueError("structured TRL global accumulation batch must equal prompt groups times generations")
        if training.parallelism.tensor_parallel_size != 1 or inference.engine.get("tensor_parallel_size", 1) != 1:
            raise ValueError("structured TRL admission currently requires tensor-parallel size 1")
    global_batch = training.runtime.global_batch_size
    if isinstance(global_batch, int) and global_batch != expected_batch:
        raise ValueError("training global batch must equal prompt groups times generations")
    plan_id = inference.engine.get("quantization_plan_id")
    if plan_id is not None and (quantization is None or plan_id != quantization.id):
        raise ValueError("rollout quantization mode must reference the selected quantization plan")


# Explicit policy_updates selections whose native execution, collection and
# recovery passed real-model GPU qualification (engine plan R124-R138):
# TRL GRPO/DAPO and SAMPO (active collection, and renderer-derived reasoning/
# answer semantic spans) with transformers generation, and native veRL SAMPO
# active collection. Each backend's own admission still
# rejects anything narrower it has not qualified (distribution, masks, vLLM).
# Every admitted selection runs on one device.
_QUALIFIED_RESOLVED_SELECTIONS: dict[str, frozenset[tuple[str, str]]] = {
    "trl": frozenset(
        {
            ("grpo", "algorithm"),
            ("dapo", "algorithm"),
            ("sampo", "algorithm"),
            ("sampo", "turn-rows"),
            ("sampo", "semantic-spans"),
        }
    ),
    "verl": frozenset({("sampo", "algorithm")}),
}


# Injected process-credit estimators qualified in training (R139 BF16/FP16):
# TRL resolved SAMPO semantic spans with the composition's likelihood scorer.
_QUALIFIED_PROCESS_CREDIT: frozenset[tuple[str, str, str, str]] = frozenset(
    {
        ("trl", "sampo", "semantic-spans", "group-centered-likelihood@1"),
    }
)


def _resolved_selection_problem(
    technique: str,
    settings: GRPOSettings | SAMPOSettings | GDPOSettings | CAPOSettings,
    training: TrainingBinding,
    inference: InferenceBinding,
) -> str | None:
    updates = settings.policy_updates
    assert updates is not None
    backend = training.backend.split("@", 1)[0]
    algorithm = settings.algorithm if isinstance(settings, GRPOSettings) else technique.lower()
    if (algorithm, updates.objective_variant) not in _QUALIFIED_RESOLVED_SELECTIONS.get(backend, frozenset()):
        return (
            f"{training.backend} has no qualified resolved policy update executor for {algorithm} "
            f"objective variant {updates.objective_variant!r}; policy_updates requires the native "
            "integration gates in the engine plan (an unset catalog objective_variant selects SAMPO turn-rows; "
            "set it explicitly to select another qualified variant)"
        )
    if (
        updates.credit_estimator is not None
        and (backend, algorithm, updates.objective_variant, updates.credit_estimator) not in _QUALIFIED_PROCESS_CREDIT
    ):
        return (
            f"process-credit estimator {updates.credit_estimator!r} has not passed native GPU qualification "
            f"for {training.backend} {algorithm} {updates.objective_variant!r}"
        )
    if (
        backend == "trl"
        and inference.backend.split("@", 1)[0] == "vllm"
        and (
            inference.engine.get("mode") != "colocate"
            or inference.engine.get("request_mode") != "async"
            or training.backend_options.get("rollout_execution") is None
        )
    ):
        # The TRL sampler correction reads vLLM's processed (temperature-applied)
        # logprobs through the colocated asynchronous collection runtime.
        return "resolved TRL policy updates with vLLM rollouts require colocated async vLLM and rollout_execution"
    if training.target.placement.get("world_size", 1) != 1:
        # Multi-GPU execution is out of scope for this release (engine plan R137).
        return "resolved policy updates are qualified on a single device; multi-GPU execution is not admitted"
    return None


@dataclass(frozen=True, slots=True)
class OnPolicyDistillationRequest:
    student: ModelVariant
    teacher: ModelVariant
    bridge: EnvironmentRolloutBridge
    settings: OnPolicyDistillationSettings
    environment: EnvironmentSelection
    training: TrainingBinding
    rollout_inference: InferenceBinding
    teacher_inference: InferenceBinding
    quantization: QuantizationPlan | None = None
    resume_from: LocalArtifactRef | None = None

    def __post_init__(self) -> None:
        if not self.bridge.dataset.examples:
            raise ValueError("on-policy distillation requires at least one rollout example")
        if self.student.id == self.teacher.id:
            raise ValueError("on-policy distillation requires distinct student and teacher variants")
        if self.rollout_inference.model.id != self.student.id:
            raise ValueError("distillation rollout inference must select the student model variant")
        if self.teacher_inference.model.id != self.teacher.id:
            raise ValueError("distillation teacher inference must select the teacher model variant")
        if self.rollout_inference.renderer != self.student.renderer_contract:
            raise ValueError("distillation rollout renderer is incompatible with the student model")
        if self.teacher_inference.renderer != self.teacher.renderer_contract:
            raise ValueError("distillation scoring renderer is incompatible with the teacher model")
        if "rollout" not in self.rollout_inference.purpose:
            raise ValueError("distillation rollout inference must declare the rollout purpose")
        if "teacher-score" not in self.teacher_inference.purpose:
            raise ValueError("distillation teacher inference must declare the teacher-score purpose")
        student_fingerprint = self.student.tokenizer_fingerprint
        teacher_fingerprint = self.teacher.tokenizer_fingerprint
        if student_fingerprint is None or teacher_fingerprint is None:
            raise ValueError("distillation requires immutable student and teacher tokenizer fingerprints")
        if student_fingerprint != teacher_fingerprint:
            raise ValueError("distillation requires identical student and teacher token-id mappings")
        _validate_training(self.student, self.settings.loop, self.training, self.quantization)
        _validate_trainer_offload("on-policy distillation", self.training, None)
        sequence_length = self.settings.max_prompt_length + self.settings.max_completion_length
        _validate_sequence_length(sequence_length, self.training)
        for role, binding in (
            ("rollout", self.rollout_inference),
            ("teacher-score", self.teacher_inference),
        ):
            engine_limit = binding.engine.get("max_model_len")
            if isinstance(engine_limit, int) and sequence_length > engine_limit:
                raise ValueError(f"{role} model length must cover distillation prompt and completion limits")
        _validate_rollout_max_tokens(self.rollout_inference, self.settings.max_completion_length)
        expected_batch = self.settings.num_prompts_per_step * self.settings.num_generations
        global_batch = self.training.runtime.global_batch_size
        if isinstance(global_batch, int) and global_batch != expected_batch:
            raise ValueError("training global batch must equal distillation prompts times generations")
        plan_id = self.rollout_inference.engine.get("quantization_plan_id")
        if plan_id is not None and (self.quantization is None or plan_id != self.quantization.id):
            raise ValueError("distillation rollout quantization must reference the selected quantization plan")


@dataclass(frozen=True, slots=True)
class SelfDistillationRequest:
    """Round-based multi-turn self-distillation: the teacher is an adapter of the policy itself.

    There is no separate teacher model or teacher-scoring binding: the teacher is an EMA (or the frozen start)
    LoRA adapter of ``policy`` that re-reads the policy's own exact tokens under a privileged context.
    """

    policy: ModelVariant
    bridge: EnvironmentRolloutBridge
    settings: SelfDistillationSettings
    environment: EnvironmentSelection
    training: TrainingBinding
    inference: InferenceBinding
    quantization: QuantizationPlan | None = None
    resume_from: LocalArtifactRef | None = None

    def __post_init__(self) -> None:
        technique = "self-distillation"
        if not self.bridge.dataset.examples:
            raise ValueError(f"{technique} requires at least one rollout example")
        if self.inference.model.id != self.policy.id:
            raise ValueError(f"{technique} inference binding must select the policy model variant")
        if self.inference.renderer != self.policy.renderer_contract:
            raise ValueError(f"{technique} inference renderer is incompatible with the policy model")
        if "rollout" not in self.inference.purpose:
            raise ValueError(f"{technique} inference binding must declare the rollout purpose")
        if self.training.update.kind not in {"lora", "qlora"}:
            raise ValueError(f"{technique} keeps its teacher as a second LoRA adapter and requires a LoRA update")
        _validate_training(self.policy, self.settings.loop, self.training, self.quantization)
        sequence_length = self.settings.max_prompt_length + self.settings.max_completion_length
        _validate_sequence_length(sequence_length, self.training)
        _validate_rollout_max_tokens(self.inference, self.settings.max_completion_length)
        if self.training.target.placement.get("world_size", 1) != 1:
            raise ValueError(f"{technique} is qualified on a single device")
        _validate_trainer_offload(technique, self.training, self.inference, batch_requests=False)
        plan_id = self.inference.engine.get("quantization_plan_id")
        if plan_id is not None and (self.quantization is None or plan_id != self.quantization.id):
            raise ValueError("rollout quantization mode must reference the selected quantization plan")


def _validate_training(
    model: ModelVariant,
    loop: TrainingLoop,
    training: TrainingBinding,
    quantization: QuantizationPlan | None,
) -> None:
    validate_parameter_update(model, training.update)
    if model.family != training.renderer.model_family:
        raise ValueError("training renderer is incompatible with the model family")
    model.conversation.reasoning_mode(training.renderer.reasoning_mode)
    if isinstance(training.update, QuantizationAwareUpdate) and quantization is None:
        raise ValueError("quantization-aware updates require a quantization plan")
    _validate_sequence_length(loop.max_length, training)
    available = training.target.placement.get("world_size", 1)
    if isinstance(available, int) and training.parallelism.required_devices > available:
        raise ValueError("training parallelism does not fit the selected execution target")


def _validate_trainer_offload(
    technique: str,
    training: TrainingBinding,
    rollout: InferenceBinding | None,
    *,
    batch_requests: bool = True,
) -> None:
    """Admit TRL ``runtime.parameter_offload`` / ``optimizer_offload`` only where the trainer can step aside.

    The TRL trainer moves to CPU while its colocated vLLM engine holds the KV cache and returns when the engine
    sleeps, so the selection needs such an engine. Other backends own their offload (veRL's FSDP offload).
    """

    runtime = training.runtime
    if not (runtime.parameter_offload or runtime.optimizer_offload) or training.backend.split("@", 1)[0] != "trl":
        return
    prefix = f"TRL {technique} runtime.parameter_offload/optimizer_offload"
    if rollout is None:
        raise ValueError(
            f"{prefix} needs a colocated vLLM rollout engine to step aside for, and this technique has none"
        )
    engine = rollout.engine
    if rollout.backend.split("@", 1)[0] != "vllm" or engine.get("mode", "colocate") != "colocate":
        raise ValueError(f"{prefix} requires a colocated vLLM rollout engine (mode: colocate)")
    if batch_requests and engine.get("sleep_during_optimization") is not True:
        raise ValueError(
            f"{prefix} requires sleep_during_optimization: true; the trainer returns to the GPU when the engine sleeps"
        )
    if batch_requests and engine.get("request_mode", "batch") != "batch":
        raise ValueError(f"{prefix} supports batch request mode only, not asynchronous rollout_execution")
    if training.update.kind == "qlora":
        raise ValueError(f"{prefix} does not support QLoRA: bitsandbytes 4-bit parameters cannot be moved to CPU")
    devices = runtime.nodes * (runtime.devices_per_node or 1)
    world_size = training.target.placement.get("world_size", 1)
    if devices != 1 or world_size != 1 or engine.get("tensor_parallel_size", 1) != 1:
        raise ValueError(f"{prefix} is qualified for one trainer process and rollout tensor-parallel size 1")


def _validate_sequence_length(length: int, training: TrainingBinding) -> None:
    divisor = training.parallelism.sequence_length_divisor
    if divisor is not None and length % divisor:
        raise ValueError("sequence length is not divisible by the training parallelism requirement")


def _validate_rollout_max_tokens(inference: InferenceBinding, expected: int) -> None:
    value = inference.sampling.get("max_tokens")
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("rollout inference sampling must declare an integer max_tokens")
    if value != expected:
        raise ValueError("rollout inference max_tokens must equal the training completion limit")


__all__ = [
    "DPORequest",
    "EnvironmentSelection",
    "GRPORequest",
    "OnPolicyDistillationRequest",
    "SAMPORequest",
    "SelfDistillationRequest",
    "SFTRequest",
]
