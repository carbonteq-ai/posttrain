"""Strict schemas and catalog decoders for train-owned selections."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Literal

from posttrain.common import CatalogRef, ContractError, ExecutionTarget, JsonValue
from posttrain.common.catalog import SelectionDecoder
from posttrain.common.selections import Selection, SelectionFamily
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from .bindings import (
    CalibrationSelection,
    FullParameterUpdate,
    LoRAUpdate,
    QLoRAUpdate,
    QuantizationAwareUpdate,
    QuantizationPlan,
    TrainingBinding,
    TrainingParallelism,
    TrainingRuntime,
)
from .profiles import (
    ActiveGroupSampling,
    AdaptiveCurriculum,
    CAPOSettings,
    DPOSettings,
    DynamicGroupSampling,
    GDPOSettings,
    GroupLengthBonus,
    GRPOSettings,
    OnPolicyDistillationSettings,
    OutcomeReward,
    RewardComponentBound,
    SAMPOSettings,
    SelfDistillationSettings,
    SFTSettings,
    SFTValidationSettings,
    TrainingLoop,
    TrainingRenderer,
)
from .reward_projection import RewardComponentProjection, RewardProjection
from .update_plan import PolicyExecutionBudget, PolicyUpdateSchedule, PolicyUpdateSettings
from .update_records import ActionSelection


class TrainCatalogSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ActionSelectionSchema(TrainCatalogSchema):
    mode: Literal["all", "spans", "roles"] = "all"
    span_ids: tuple[str, ...] = ()
    roles: tuple[str, ...] = ()


class PolicyUpdateScheduleSchema(TrainCatalogSchema):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    unit: Literal["episode", "turn", "selected-token"]
    budget: int = Field(gt=0)
    epochs: int = Field(default=1, gt=0)
    order: Literal["native", "shuffle"] = "native"
    seed: int = 42
    final_policy: Literal["include", "drop", "error"] = "include"
    max_applied_updates: int | None = Field(default=None, gt=0)


class PolicyExecutionBudgetSchema(TrainCatalogSchema):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    records: int = Field(gt=0)
    context_tokens: int = Field(gt=0)
    statistic_bytes: int = Field(gt=0)
    oversized_policy: Literal["error"] = "error"


class PolicyUpdateSettingsSchema(TrainCatalogSchema):
    schedule: PolicyUpdateScheduleSchema
    execution: PolicyExecutionBudgetSchema
    # Unset selects the algorithm's reference objective (SAMPO: turn rows, as the authors apply
    # GSPO to each turn row; every other algorithm: its own objective).
    objective_variant: Literal["algorithm", "semantic-spans", "turn-rows"] | None = None
    policy_selection: ActionSelectionSchema = Field(default_factory=ActionSelectionSchema)
    kl_selection: ActionSelectionSchema = Field(default_factory=ActionSelectionSchema)
    denominator: Literal["selected", "original-eligible"] = "selected"
    empty_policy: Literal["reject", "omit", "zero"] = "reject"
    revision: Literal["1"] = "1"
    credit_estimator: str | None = None


def _decode_policy_updates(
    payload: PolicyUpdateSettingsSchema | None,
    *,
    reference: Literal["algorithm", "turn-rows"] = "algorithm",
) -> PolicyUpdateSettings | None:
    if payload is None:
        return None
    return PolicyUpdateSettings(
        schedule=PolicyUpdateSchedule(**payload.schedule.model_dump()),
        execution=PolicyExecutionBudget(**payload.execution.model_dump()),
        objective_variant=payload.objective_variant or reference,
        policy_selection=ActionSelection(**payload.policy_selection.model_dump()),
        kl_selection=ActionSelection(**payload.kl_selection.model_dump()),
        denominator=payload.denominator,
        empty_policy=payload.empty_policy,
        revision=payload.revision,
        credit_estimator=payload.credit_estimator,
    )


class RendererSchema(TrainCatalogSchema):
    id: str
    model_family: str
    implementation: Literal["qwen3.5", "default"]
    reasoning_mode: str


class FullUpdateSchema(TrainCatalogSchema):
    kind: Literal["full"]


class LoRAUpdateSchema(TrainCatalogSchema):
    kind: Literal["lora"]
    rank: int = Field(default=8, gt=0)
    alpha: int = Field(default=16, gt=0)
    dropout: float = Field(default=0.0, ge=0, lt=1)
    target_modules: str = "all-linear"


class QLoRAUpdateSchema(TrainCatalogSchema):
    kind: Literal["qlora"]
    quant_type: Literal["nf4"] = "nf4"
    compute_dtype: Literal["bfloat16"] = "bfloat16"
    double_quant: bool = True
    rank: int = Field(default=8, gt=0)
    alpha: int = Field(default=16, gt=0)
    dropout: float = Field(default=0.0, ge=0, lt=1)
    target_modules: str = "all-linear"


class QATUpdateSchema(TrainCatalogSchema):
    kind: Literal["quantization-aware"]
    fake_quantization: bool = True


type UpdateSchema = Annotated[
    FullUpdateSchema | LoRAUpdateSchema | QLoRAUpdateSchema | QATUpdateSchema,
    Field(discriminator="kind"),
]


class ParallelismSchema(TrainCatalogSchema):
    tensor_parallel_size: int = Field(default=1, gt=0)
    context_parallel_size: int = Field(default=1, gt=0)
    expert_parallel_size: int = Field(default=1, gt=0)
    sequence_length_divisor: int | None = Field(default=None, gt=0)


class TrainingRuntimeSchema(TrainCatalogSchema):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    global_batch_size: int | None = Field(default=None, gt=0)
    nodes: int = Field(default=1, gt=0)
    devices_per_node: int | None = Field(default=None, gt=0)
    parameter_offload: bool = False
    optimizer_offload: bool = False
    timeout_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class TrainingLoopSchema(TrainCatalogSchema):
    max_steps: int = Field(gt=0)
    max_length: int = Field(default=512, gt=0)
    per_device_batch_size: int = Field(default=1, gt=0)
    gradient_accumulation_steps: int = Field(default=1, gt=0)
    learning_rate: float = Field(default=2e-4, gt=0)
    warmup_ratio: float = Field(default=0.0, ge=0, lt=1)
    lr_scheduler_type: Literal["linear", "constant", "constant_with_warmup"] = "linear"
    max_grad_norm: float = Field(default=1.0, gt=0)
    logging_steps: int = Field(default=1, gt=0)
    checkpoint_steps: int = Field(default=1, ge=0)
    checkpoint_limit: int = Field(default=1, gt=0)
    seed: int = 42
    gradient_checkpointing: bool = True


class TrainingBindingSchema(TrainCatalogSchema):
    selection_type: Literal["training-binding"]
    id: str
    revision: str
    backend: str
    renderer: RendererSchema
    update: UpdateSchema
    target: str
    parallelism: ParallelismSchema = Field(default_factory=ParallelismSchema)
    runtime: TrainingRuntimeSchema = Field(default_factory=TrainingRuntimeSchema)
    backend_options: dict[str, JsonValue] = Field(default_factory=dict)


class SFTValidationSettingsSchema(TrainCatalogSchema):
    steps: int = Field(gt=0)
    per_device_batch_size: int | None = Field(default=None, gt=0)
    on_start: bool = False
    at_end: bool = True


class SFTSettingsSchema(TrainCatalogSchema):
    selection_type: Literal["sft-settings"]
    id: str
    revision: str = "1"
    loop: TrainingLoopSchema
    validation: SFTValidationSettingsSchema | None = None


class DPOSettingsSchema(TrainCatalogSchema):
    selection_type: Literal["dpo-settings"]
    id: str
    revision: str = "1"
    loop: TrainingLoopSchema
    beta: float = Field(default=0.1, gt=0)
    loss_kernel: Literal["liger", "torch"] = "torch"


class DynamicGroupSamplingSchema(TrainCatalogSchema):
    max_candidate_batches: int = Field(default=10, gt=0)


class ActiveGroupSamplingSchema(TrainCatalogSchema):
    max_candidate_batches: int = Field(default=10, gt=0)
    oversample: int = Field(
        default=0,
        ge=0,
        description=(
            "Extra prompt groups (not rows or episodes) generated in the first active-sampling round beyond "
            "num_prompts_per_step. Surplus groups with reward spread are discarded. The first round, "
            "(num_prompts_per_step + oversample) x num_generations episodes, must fit the rollout concurrency."
        ),
    )
    oversample_refill: int = Field(
        default=0,
        ge=0,
        description=(
            "Extra prompt groups (not rows or episodes) generated in each refill round beyond the missing groups; "
            "a refill round never exceeds the first round."
        ),
    )
    retain: Literal["first", "learning_signal"] = Field(
        default="first",
        description=(
            "Which groups with reward spread to keep when more finish than the update needs: first (candidate "
            "order) or learning_signal (largest mean absolute deviation of shaped rewards from the group mean, "
            "ties in candidate order). learning_signal requires policy_updates."
        ),
    )


class AdaptiveCurriculumSchema(TrainCatalogSchema):
    class_field: str = Field(min_length=1)
    policy: Literal["quota", "yield_first"] = "quota"
    class_exploration: float = Field(default=0.2, gt=0, le=1, allow_inf_nan=False)
    task_discovery: float = Field(default=0.2, ge=0, le=1, allow_inf_nan=False)
    history_groups: int = Field(default=4, gt=0)
    seed: int = 42
    exploration_share: float = Field(default=0.2, ge=0, le=1, allow_inf_nan=False)
    uncertainty_weight: float = Field(default=4.0, ge=0, allow_inf_nan=False)
    evidence_half_life_steps: float = Field(default=20.0, gt=0, allow_inf_nan=False)
    yield_prior_strength: float = Field(default=4.0, gt=0, allow_inf_nan=False)
    exploration: float | None = Field(default=None, gt=0, le=1, allow_inf_nan=False)


class RewardComponentBoundSchema(TrainCatalogSchema):
    component: str
    minimum: float | None = Field(default=None, allow_inf_nan=False)
    maximum: float | None = Field(default=None, allow_inf_nan=False)


class OutcomeRewardSchema(TrainCatalogSchema):
    weights: dict[str, float] = Field(
        description="Reward-projection component name to weight; the GRPO reward is the weighted sum."
    )
    gates: dict[str, tuple[RewardComponentBoundSchema, ...]] = Field(
        default_factory=dict,
        description=(
            "Weighted component name to bounds that must all hold for the term to count, for example "
            "partial_credit only when harm_count <= 0."
        ),
    )


class GroupLengthBonusSchema(TrainCatalogSchema):
    amount: float = Field(gt=0, allow_inf_nan=False)
    length_component: str
    eligible: tuple[RewardComponentBoundSchema, ...]
    margin: float = Field(default=0.0, ge=0, lt=1)
    min_eligible: int = Field(default=2, ge=2)


class GRPOSettingsSchema(TrainCatalogSchema):
    selection_type: Literal["grpo-settings"]
    id: str
    revision: str = "1"
    loop: TrainingLoopSchema
    policy_updates: PolicyUpdateSettingsSchema | None = None
    num_prompts_per_step: int = Field(default=1, gt=0)
    num_generations: int = Field(default=2, ge=2)
    max_prompt_length: int = Field(default=256, gt=0)
    max_completion_length: int = Field(default=128, gt=0)
    beta: float = Field(default=0.0, ge=0)
    importance_sampling_mode: Literal["token_truncate", "token_mask", "sequence_truncate", "sequence_mask"] = (
        "sequence_truncate"
    )
    importance_sampling_clip_min: float | None = Field(default=0.1, gt=0)
    importance_sampling_clip_max: float | None = Field(default=3.0, gt=0)
    algorithm: Literal["grpo", "dapo", "olmo3"] = "grpo"
    advantage_scaling: Literal["group", "batch", "none"] = "group"
    clip_epsilon_low: float = Field(default=0.2, gt=0, allow_inf_nan=False)
    clip_epsilon_high: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    dynamic_sampling: DynamicGroupSamplingSchema | None = None
    active_sampling: ActiveGroupSamplingSchema | None = None
    adaptive_curriculum: AdaptiveCurriculumSchema | None = None
    shuffle_prompts: bool = False
    mask_truncated_completions: bool = False
    overlong_buffer_tokens: int | None = Field(default=None, gt=0)
    overlong_penalty_factor: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    truncation_penalty: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    max_admission_attempts: int = Field(default=3, gt=0)
    kl_reference: Literal["base", "start"] = Field(
        default="base",
        description=(
            "KL reference when beta > 0: 'base' is the foundation model, 'start' the checkpoint the run started "
            "from. They differ only when a run continues a trained adapter; a fresh LoRA adapter starts at zero."
        ),
    )
    outcome_reward: OutcomeRewardSchema | None = None
    length_bonus: GroupLengthBonusSchema | None = None
    min_group_spread: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        description="Prompt groups whose shaped rewards span less than this get advantage 0.",
    )


class OnPolicyDistillationSettingsSchema(TrainCatalogSchema):
    selection_type: Literal["on-policy-distillation-settings"]
    id: str
    revision: str = "1"
    loop: TrainingLoopSchema
    temperature: float = Field(default=1.0, gt=0)
    num_prompts_per_step: int = Field(default=1, gt=0)
    num_generations: int = Field(default=1, gt=0)
    max_prompt_length: int = Field(default=256, gt=0)
    max_completion_length: int = Field(default=128, gt=0)


class SelfDistillationSettingsSchema(TrainCatalogSchema):
    selection_type: Literal["self-distillation-settings"]
    id: str
    revision: str = "1"
    loop: TrainingLoopSchema
    num_prompts_per_round: int = Field(default=1, gt=0)
    num_generations: int = Field(default=1, gt=0)
    max_prompt_length: int = Field(default=256, gt=0)
    max_completion_length: int = Field(default=128, gt=0)
    episodes_per_step: int = Field(default=8, gt=0)
    temperature: float = Field(default=1.0, gt=0)
    teacher: Literal["ema", "start"] = "ema"
    teacher_update_rate: float = Field(default=0.01, ge=0, le=1, allow_inf_nan=False)
    teacher_context: str = "outcome"
    teacher_thinking: Literal["copy", "muted"] = "copy"
    success_threshold: float = Field(default=1.0, allow_inf_nan=False)
    loss_tokens: Literal[
        "all", "tail", "reasoning+calls", "calls", "calls+anchor", "calls+anchor+decision", "reasoning+calls+decision"
    ] = "all"
    untrained_call_parameters: tuple[str, ...] = ()
    distillation_topk: int = Field(default=20, gt=0)
    distillation_alpha: float = Field(default=1.0, ge=0, le=1, allow_inf_nan=False)
    importance_ratio_cap: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    loss_chunk_size: int = Field(default=1024, gt=0)


class SAMPOSettingsSchema(TrainCatalogSchema):
    selection_type: Literal["sampo-settings"]
    id: str
    revision: str = "1"
    loop: TrainingLoopSchema
    policy_updates: PolicyUpdateSettingsSchema | None = None
    num_prompts_per_step: int = Field(default=1, gt=0)
    num_generations: int = Field(default=2, ge=2)
    max_prompt_length: int = Field(default=256, gt=0)
    max_completion_length: int = Field(default=128, gt=0)
    beta: float = Field(default=0.0, ge=0)
    discount_gamma: float = Field(default=0.95, gt=0, le=1, allow_inf_nan=False)
    step_advantage_weight: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    goal_credit: Literal["none", "group-relative", "verified-sign"] = "none"
    goal_credit_scale: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    anchor_fallback: Literal["none", "environment-state"] = "none"
    advantage_normalization: Literal["mean", "mean_std"] = "mean"
    clip_epsilon_low: float = Field(default=0.003, gt=0, allow_inf_nan=False)
    clip_epsilon_high: float = Field(default=0.004, gt=0, allow_inf_nan=False)
    active_sampling: ActiveGroupSamplingSchema = Field(
        default_factory=lambda: ActiveGroupSamplingSchema(max_candidate_batches=3)
    )
    adaptive_curriculum: AdaptiveCurriculumSchema | None = None
    importance_sampling_mode: Literal["token_truncate", "token_mask", "sequence_truncate", "sequence_mask"] = (
        "token_truncate"
    )
    importance_sampling_clip_min: float | None = Field(default=None, gt=0)
    importance_sampling_clip_max: float | None = Field(default=2.0, gt=0)
    truncation_penalty: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    shuffle_prompts: bool = False
    mask_truncated_completions: bool = False
    max_admission_attempts: int = Field(default=1, gt=0)
    kl_reference: Literal["base", "start"] = Field(
        default="base",
        description=(
            "KL reference when beta > 0: 'base' is the foundation model, 'start' the checkpoint the run started "
            "from. They differ only when a run continues a trained adapter; a fresh LoRA adapter starts at zero."
        ),
    )
    outcome_reward: OutcomeRewardSchema | None = None
    length_bonus: GroupLengthBonusSchema | None = None
    policy_ratio: Literal["sequence", "token"] = Field(
        default="sequence",
        description="'sequence' is SAMPO's GSPO ratio; 'token' keeps the hierarchical advantages (GiGPO).",
    )
    refill_groups: bool = Field(
        default=True,
        description="Refill prompt groups without episode-reward spread (VORTEX); false trains every generated group.",
    )
    turn_anchor: Literal["observation", "progress"] = Field(
        default="observation",
        description="'observation' is GiGPO's anchor; 'progress' groups turns by goals reached and harm so far (KnowGPO).",
    )
    turn_advantage: Literal["return", "potential", "td"] = Field(
        default="return",
        description="'return' is GiGPO's turn advantage; 'potential' adds PGPO's potential-difference term.",
    )
    potential_gamma: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)
    potential_alpha: float = Field(default=2.0, ge=0, allow_inf_nan=False)
    potential_beta: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    potential_prior_strength: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    harm_turn_credit: Literal["net", "non_positive"] = "net"


class StructuredRLSettingsSchema(TrainCatalogSchema):
    id: str
    revision: str = "1"
    loop: TrainingLoopSchema
    policy_updates: PolicyUpdateSettingsSchema | None = None
    num_prompts_per_step: int = Field(default=1, gt=0)
    num_generations: int = Field(default=2, ge=2)
    max_prompt_length: int = Field(default=256, gt=0)
    max_completion_length: int = Field(default=128, gt=0)
    beta: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    clip_epsilon_low: float = Field(default=0.2, gt=0, lt=1, allow_inf_nan=False)
    clip_epsilon_high: float = Field(default=0.2, gt=0, allow_inf_nan=False)
    max_admission_attempts: int = Field(default=3, gt=0)
    shuffle_prompts: bool = False


class GDPOSettingsSchema(StructuredRLSettingsSchema):
    selection_type: Literal["gdpo-settings"]
    component_names: tuple[str, ...]
    component_weights: tuple[float, ...]
    epsilon: float = Field(default=1e-4, gt=0, allow_inf_nan=False)
    normalization_population: Literal["rollout"] = "rollout"
    numerical_profile: Literal["gdpo-rollout-sample-std@1"] = "gdpo-rollout-sample-std@1"


class CAPOSettingsSchema(StructuredRLSettingsSchema):
    selection_type: Literal["capo-settings"]
    outcome_component: str = "outcome"
    outcome_weight: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    process_weight: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    epsilon: float = Field(default=1e-6, gt=0, allow_inf_nan=False)
    numerical_profile: Literal["capo-paper-sample-std@1"] = "capo-paper-sample-std@1"


class RewardProjectionSchema(TrainCatalogSchema):
    selection_type: Literal["reward-projection"]
    id: str
    revision: str
    components: tuple[RewardComponentProjection, ...]
    process_info_key: str | None = None
    scorer_digest: str | None = None
    turns_info_key: str | None = None
    turn_reward_key: str | None = None
    turn_error_key: str | None = None
    turn_reward_includes_terminal_outcome: bool | None = None
    turn_goal_prefix: str | None = None
    turn_harm_key: str | None = None
    turn_state_key: str | None = None


type TrainingSelectionSchema = Annotated[
    TrainingBindingSchema
    | SFTSettingsSchema
    | DPOSettingsSchema
    | GRPOSettingsSchema
    | SAMPOSettingsSchema
    | GDPOSettingsSchema
    | CAPOSettingsSchema
    | OnPolicyDistillationSettingsSchema
    | SelfDistillationSettingsSchema
    | RewardProjectionSchema,
    Field(discriminator="selection_type"),
]


class CalibrationSchema(TrainCatalogSchema):
    dataset_id: str
    dataset_revision: str
    sample_count: int = Field(gt=0)
    sequence_length: int = Field(gt=0)
    batch_size: int = Field(default=1, gt=0)
    dataset_config: str | None = None
    split: str = "train"
    text_column: str = "text"


class QuantizationPlanSchema(TrainCatalogSchema):
    id: str
    revision: str
    method: Literal["awq", "rtn", "gptq", "gguf", "qat"]
    recipe: str
    recipe_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    weight_format: str
    backend: str
    dependency_lock_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    activation_format: str | None = None
    excluded_modules: tuple[str, ...] = ()
    calibration: CalibrationSchema | None = None
    output_weight_precision: str = "int4"
    output_quantization: dict[str, JsonValue] = Field(default_factory=dict)


def decode_training_selection(
    ref: CatalogRef,
    data: Mapping[str, object],
    known: Mapping[CatalogRef, Selection],
) -> Selection:
    payload = TypeAdapter(TrainingSelectionSchema).validate_python(data)
    if isinstance(payload, RewardProjectionSchema):
        return RewardProjection(
            payload.id,
            payload.revision,
            payload.components,
            payload.process_info_key,
            payload.scorer_digest,
            payload.turns_info_key,
            payload.turn_reward_key,
            payload.turn_error_key,
            payload.turn_reward_includes_terminal_outcome,
            payload.turn_goal_prefix,
            payload.turn_harm_key,
            payload.turn_state_key,
        )
    if isinstance(payload, GDPOSettingsSchema | CAPOSettingsSchema):
        settings_type = GDPOSettings if isinstance(payload, GDPOSettingsSchema) else CAPOSettings
        return settings_type(
            **payload.model_dump(exclude={"selection_type", "loop", "policy_updates"}),
            loop=TrainingLoop(**payload.loop.model_dump()),
            policy_updates=_decode_policy_updates(payload.policy_updates),
        )
    if isinstance(payload, SFTSettingsSchema):
        validation = (
            SFTValidationSettings(**payload.validation.model_dump()) if payload.validation is not None else None
        )
        return SFTSettings(
            payload.id,
            TrainingLoop(**payload.loop.model_dump()),
            payload.revision,
            validation,
        )
    if isinstance(payload, DPOSettingsSchema):
        return DPOSettings(
            payload.id,
            TrainingLoop(**payload.loop.model_dump()),
            beta=payload.beta,
            loss_kernel=payload.loss_kernel,
            revision=payload.revision,
        )
    if isinstance(payload, GRPOSettingsSchema):
        values = payload.model_dump(exclude={"selection_type", "id", "revision", "loop"})
        values["policy_updates"] = _decode_policy_updates(payload.policy_updates)
        dynamic_sampling = values.pop("dynamic_sampling")
        if dynamic_sampling is not None:
            values["dynamic_sampling"] = DynamicGroupSampling(**dynamic_sampling)
        active_sampling = values.pop("active_sampling")
        if active_sampling is not None:
            values["active_sampling"] = ActiveGroupSampling(**active_sampling)
        adaptive_curriculum = values.pop("adaptive_curriculum")
        if adaptive_curriculum is not None:
            values["adaptive_curriculum"] = AdaptiveCurriculum(**adaptive_curriculum)
        values.update(_decode_episode_reward(payload.outcome_reward, payload.length_bonus))
        return GRPOSettings(
            payload.id,
            TrainingLoop(**payload.loop.model_dump()),
            revision=payload.revision,
            **values,
        )
    if isinstance(payload, OnPolicyDistillationSettingsSchema):
        values = payload.model_dump(exclude={"selection_type", "id", "revision", "loop"})
        return OnPolicyDistillationSettings(
            payload.id,
            TrainingLoop(**payload.loop.model_dump()),
            revision=payload.revision,
            **values,
        )
    if isinstance(payload, SelfDistillationSettingsSchema):
        values = payload.model_dump(exclude={"selection_type", "id", "revision", "loop"})
        return SelfDistillationSettings(
            payload.id,
            TrainingLoop(**payload.loop.model_dump()),
            revision=payload.revision,
            **values,
        )
    if isinstance(payload, SAMPOSettingsSchema):
        values = payload.model_dump(exclude={"selection_type", "id", "revision", "loop"})
        values["policy_updates"] = _decode_policy_updates(payload.policy_updates, reference="turn-rows")
        values["active_sampling"] = ActiveGroupSampling(**values["active_sampling"])
        adaptive_curriculum = values.pop("adaptive_curriculum")
        if adaptive_curriculum is not None:
            values["adaptive_curriculum"] = AdaptiveCurriculum(**adaptive_curriculum)
        values.update(_decode_episode_reward(payload.outcome_reward, payload.length_bonus))
        return SAMPOSettings(
            payload.id,
            TrainingLoop(**payload.loop.model_dump()),
            revision=payload.revision,
            **values,
        )
    target_ref = CatalogRef("target", payload.target)
    target = known.get(target_ref)
    if not isinstance(target, ExecutionTarget):
        raise ContractError(f"unresolved catalog link: target/{payload.target}")
    renderer = TrainingRenderer(**payload.renderer.model_dump())
    update_data = payload.update.model_dump()
    kind = update_data.pop("kind")
    update = {
        "full": FullParameterUpdate,
        "lora": LoRAUpdate,
        "qlora": QLoRAUpdate,
        "quantization-aware": QuantizationAwareUpdate,
    }[kind](**update_data)
    return TrainingBinding(
        id=payload.id,
        revision=payload.revision,
        backend=payload.backend,
        renderer=renderer,
        update=update,
        target=target,
        parallelism=TrainingParallelism(**payload.parallelism.model_dump()),
        runtime=TrainingRuntime(**payload.runtime.model_dump()),
        backend_options=payload.backend_options,
    )


def _decode_episode_reward(
    outcome: OutcomeRewardSchema | None, bonus: GroupLengthBonusSchema | None
) -> dict[str, OutcomeReward | GroupLengthBonus | None]:
    """The shared GRPO/SAMPO episode-reward fields, decoded from their catalog form."""

    return {
        "outcome_reward": (
            None
            if outcome is None
            else OutcomeReward(
                tuple(outcome.weights.items()),
                gates=tuple(
                    (name, tuple(RewardComponentBound(**bound.model_dump()) for bound in bounds))
                    for name, bounds in outcome.gates.items()
                ),
            )
        ),
        "length_bonus": (
            None
            if bonus is None
            else GroupLengthBonus(
                amount=bonus.amount,
                length_component=bonus.length_component,
                eligible=tuple(RewardComponentBound(**bound.model_dump()) for bound in bonus.eligible),
                margin=bonus.margin,
                min_eligible=bonus.min_eligible,
            )
        ),
    }


def decode_quantization_selection(
    ref: CatalogRef,
    data: Mapping[str, object],
    known: Mapping[CatalogRef, Selection],
) -> Selection:
    del ref, known
    payload = QuantizationPlanSchema.model_validate(data)
    values = payload.model_dump()
    calibration = values.pop("calibration")
    return QuantizationPlan(
        **values,
        calibration=CalibrationSelection(**calibration) if calibration is not None else None,
    )


TRAIN_CATALOG_DECODERS: Mapping[SelectionFamily, SelectionDecoder] = {
    "training": decode_training_selection,
    "quantization": decode_quantization_selection,
}

__all__ = [
    "AdaptiveCurriculumSchema",
    "DPOSettingsSchema",
    "GRPOSettingsSchema",
    "OnPolicyDistillationSettingsSchema",
    "QuantizationPlanSchema",
    "SAMPOSettingsSchema",
    "SelfDistillationSettingsSchema",
    "SFTSettingsSchema",
    "TRAIN_CATALOG_DECODERS",
    "TrainingBindingSchema",
    "TrainingRuntimeSchema",
    "TrainingLoopSchema",
    "decode_quantization_selection",
    "decode_training_selection",
]
