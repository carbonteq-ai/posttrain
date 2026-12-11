"""Public request builders for environment-backed training."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from posttrain.common import InferenceBinding, ModelVariant

from .bindings import QuantizationPlan, TrainingBinding
from .integrations.verifiers import (
    VerifiersEnvironmentSelection,
    create_verifiers_training_bridge,
)
from .online_rl import PolicySampling, policy_sampling_from_binding, policy_sampling_from_environment
from .profiles import (
    CAPOSettings,
    GDPOSettings,
    GRPOSettings,
    OnPolicyDistillationSettings,
    SAMPOSettings,
    SelfDistillationSettings,
)
from .requests import (
    CAPORequest,
    GDPORequest,
    GRPORequest,
    OnPolicyDistillationRequest,
    SAMPORequest,
    SelfDistillationRequest,
)
from .reward_projection import RewardProjection


def build_verifiers_structured_request(
    *,
    policy: ModelVariant,
    environment: VerifiersEnvironmentSelection,
    settings: GDPOSettings | CAPOSettings,
    reward_projection: RewardProjection,
    training: TrainingBinding,
    inference: InferenceBinding,
    trace_path: Path,
    run_id: str,
    tasks: Mapping[int, Any] | None = None,
    quantization: QuantizationPlan | None = None,
    reference: ModelVariant | None = None,
) -> GDPORequest | CAPORequest:
    """Compose explicit evidence projection without moving reward meaning into a backend."""
    names = {component.name for component in reward_projection.components}
    required = settings.component_names if isinstance(settings, GDPOSettings) else (settings.outcome_component,)
    if not set(required).issubset(names):
        raise ValueError("reward projection does not supply the algorithm's required components")
    if (
        isinstance(settings, CAPOSettings)
        and reward_projection.process_info_key is None
        and reward_projection.turn_error_key is None
    ):
        raise ValueError("CAPO requires an explicit retained-process-evidence projection")
    sampling = validate_verifiers_policy_sampling(environment, inference, settings.max_completion_length)
    bridge = create_verifiers_training_bridge(
        environment,
        trace_path,
        run_id,
        sampling=sampling,
        purpose="gdpo" if isinstance(settings, GDPOSettings) else "capo",
        tasks=tasks,
        model_identity=policy.trace_identity(),
        reward_projection=reward_projection,
        policy_update_context_contract="causal-text@1" if settings.policy_updates is not None else None,
    )
    if isinstance(settings, GDPOSettings):
        return GDPORequest(policy, bridge, settings, environment, training, inference, quantization, reference)
    return CAPORequest(policy, bridge, settings, environment, training, inference, quantization, reference)


def build_verifiers_grpo_request(
    *,
    policy: ModelVariant,
    environment: VerifiersEnvironmentSelection,
    settings: GRPOSettings,
    training: TrainingBinding,
    inference: InferenceBinding,
    trace_path: Path,
    run_id: str,
    tasks: Mapping[int, Any] | None = None,
    quantization: QuantizationPlan | None = None,
    reference: ModelVariant | None = None,
    reward_projection: RewardProjection | None = None,
) -> GRPORequest:
    """Build the public GRPO request directly from an environment binding.

    A reward projection (`train/grpo-projected@1`) supplies the named components that
    `GRPOSettings.outcome_reward` and `GRPOSettings.length_bonus` read.
    """

    required = settings.reward_components
    if required and reward_projection is None:
        raise ValueError("GRPO outcome_reward or length_bonus requires a reward projection (train/grpo-projected@1)")
    if reward_projection is not None:
        missing = set(required) - {component.name for component in reward_projection.components}
        if missing:
            raise ValueError(f"reward projection does not supply GRPO reward components: {', '.join(sorted(missing))}")
    sampling = validate_verifiers_policy_sampling(environment, inference, settings.max_completion_length)
    bridge = create_verifiers_training_bridge(
        environment,
        trace_path,
        run_id,
        sampling=sampling,
        purpose=settings.algorithm,
        tasks=tasks,
        model_identity=policy.trace_identity(),
        reward_projection=reward_projection,
        policy_update_context_contract="causal-text@1" if settings.policy_updates is not None else None,
    )
    return GRPORequest(
        policy=policy,
        bridge=bridge,
        settings=settings,
        environment=environment,
        training=training,
        inference=inference,
        quantization=quantization,
        reference=reference,
    )


def build_verifiers_distillation_request(
    *,
    student: ModelVariant,
    teacher: ModelVariant,
    environment: VerifiersEnvironmentSelection,
    settings: OnPolicyDistillationSettings,
    training: TrainingBinding,
    rollout_inference: InferenceBinding,
    teacher_inference: InferenceBinding,
    trace_path: Path,
    run_id: str,
    tasks: Mapping[int, Any] | None = None,
    quantization: QuantizationPlan | None = None,
) -> OnPolicyDistillationRequest:
    """Build the public distillation request directly from an environment binding."""

    sampling = validate_verifiers_policy_sampling(
        environment,
        rollout_inference,
        settings.max_completion_length,
        default_temperature=settings.temperature,
    )
    bridge = create_verifiers_training_bridge(
        environment,
        trace_path,
        run_id,
        sampling=sampling,
        purpose="distill",
        tasks=tasks,
        model_identity=student.trace_identity(),
    )
    return OnPolicyDistillationRequest(
        student=student,
        teacher=teacher,
        bridge=bridge,
        settings=settings,
        environment=environment,
        training=training,
        rollout_inference=rollout_inference,
        teacher_inference=teacher_inference,
        quantization=quantization,
    )


def build_verifiers_sampo_request(
    *,
    policy: ModelVariant,
    environment: VerifiersEnvironmentSelection,
    settings: SAMPOSettings,
    training: TrainingBinding,
    inference: InferenceBinding,
    trace_path: Path,
    run_id: str,
    tasks: Mapping[int, Any] | None = None,
    quantization: QuantizationPlan | None = None,
    reference: ModelVariant | None = None,
    reward_projection: RewardProjection | None = None,
) -> SAMPORequest:
    """Build a SAMPO request from a multi-turn Verifiers environment.

    `SAMPOSettings.outcome_reward` and `length_bonus` read named components from the
    reward projection (`train/sampo-turns@1`), with the same meaning as for GRPO.
    """

    required = settings.reward_components
    if required and reward_projection is None:
        raise ValueError("SAMPO outcome_reward or length_bonus requires a reward projection (train/sampo-turns@1)")
    if settings.turn_anchor == "progress" and (
        reward_projection is None
        or reward_projection.turn_goal_prefix is None
        or reward_projection.turn_harm_key is None
    ):
        raise ValueError(
            "SAMPO progress anchors need per-turn goals and harms (projection turn_goal_prefix/turn_harm_key)"
        )
    if reward_projection is not None:
        missing = set(required) - {component.name for component in reward_projection.components}
        if missing:
            raise ValueError(f"reward projection does not supply SAMPO reward components: {', '.join(sorted(missing))}")
    sampling = validate_verifiers_policy_sampling(environment, inference, settings.max_completion_length)
    bridge = create_verifiers_training_bridge(
        environment,
        trace_path,
        run_id,
        sampling=sampling,
        purpose="sampo",
        tasks=tasks,
        model_identity=policy.trace_identity(),
        reward_projection=reward_projection,
        policy_update_context_contract="causal-text@1" if settings.policy_updates is not None else None,
    )
    return SAMPORequest(
        policy=policy,
        bridge=bridge,
        settings=settings,
        environment=environment,
        training=training,
        inference=inference,
        quantization=quantization,
        reference=reference,
    )


def build_verifiers_self_distillation_request(
    *,
    policy: ModelVariant,
    environment: VerifiersEnvironmentSelection,
    settings: SelfDistillationSettings,
    training: TrainingBinding,
    inference: InferenceBinding,
    trace_path: Path,
    run_id: str,
    tasks: Mapping[int, Any] | None = None,
    quantization: QuantizationPlan | None = None,
) -> SelfDistillationRequest:
    """Build a multi-turn self-distillation request from a Verifiers environment."""

    sampling = validate_verifiers_policy_sampling(
        environment,
        inference,
        settings.max_completion_length,
        default_temperature=settings.temperature,
    )
    bridge = create_verifiers_training_bridge(
        environment,
        trace_path,
        run_id,
        sampling=sampling,
        purpose="self_distill",
        tasks=tasks,
        model_identity=policy.trace_identity(),
    )
    return SelfDistillationRequest(
        policy=policy,
        bridge=bridge,
        settings=settings,
        environment=environment,
        training=training,
        inference=inference,
        quantization=quantization,
    )


def validate_verifiers_policy_sampling(
    environment: VerifiersEnvironmentSelection,
    inference: InferenceBinding,
    max_tokens: int,
    *,
    default_temperature: float = 1.0,
) -> PolicySampling:
    environment_sampling = policy_sampling_from_environment(environment.sampling)
    inference_sampling = policy_sampling_from_binding(
        inference,
        max_tokens,
        default_temperature=default_temperature,
    )
    if environment_sampling != inference_sampling:
        raise ValueError(
            "environment and rollout inference must declare the same complete sampling policy: "
            f"environment={environment_sampling!r}, inference={inference_sampling!r}"
        )
    return inference_sampling


__all__ = [
    "build_verifiers_structured_request",
    "build_verifiers_distillation_request",
    "build_verifiers_grpo_request",
    "build_verifiers_sampo_request",
    "build_verifiers_self_distillation_request",
    "validate_verifiers_policy_sampling",
]
