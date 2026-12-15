"""Technique-stable standard job definitions."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any, Literal

from posttrain.common import (
    ContractError,
    ExecutionTarget,
    HostedInferenceBinding,
    InferenceBinding,
    JudgeInferenceBinding,
    LocalArtifactRef,
    ModelVariant,
    RunContext,
    StoredArtifactRef,
    TrackioArtifactRef,
    Workload,
)
from posttrain.data import (
    DatasetLoadPlan,
    DatasetPrepareRequest,
    PreferenceDataSource,
    SupervisedDataSource,
    prepare,
)
from posttrain.environment import EnvironmentBinding
from posttrain.eval import (
    EvaluateRequest,
    EvaluationBudget,
    EvaluationEndpoint,
    EvaluationPlan,
    EvaluationResult,
    RemoteEvaluationBinding,
    domain,
    general,
)
from posttrain.serve import (
    GenerationRequest,
    GenerationResult,
    ProbeResult,
    ServeBenchmarkRequest,
    ServeLaunchRequest,
    benchmark,
    generate,
    launch,
    probe,
)
from posttrain.train import (
    CAPORequest,
    CAPOSettings,
    DPORequest,
    DPOSettings,
    GDPORequest,
    GDPOSettings,
    GRPORequest,
    GRPOSettings,
    OnPolicyDistillationRequest,
    OnPolicyDistillationSettings,
    QuantizationPlan,
    RewardProjection,
    SAMPORequest,
    SAMPOSettings,
    SelfDistillationRequest,
    SelfDistillationSettings,
    SFTRequest,
    SFTSettings,
    TrainingBinding,
    TrainingLoop,
    TransformRequest,
    TransformResult,
    build_verifiers_distillation_request,
    build_verifiers_grpo_request,
    build_verifiers_sampo_request,
    build_verifiers_self_distillation_request,
    build_verifiers_structured_request,
    capo,
    distill,
    dpo,
    gdpo,
    grpo,
    kl_reference_problem,
    oversampled_round_capacity_error,
    run_llm_compressor,
    sampo,
    self_distill,
    sft,
    transform,
    validate_verifiers_policy_sampling,
    verl_grpo_settings_problem,
    verl_training_loop_problem,
)
from posttrain.work import JobDefinition, ResolvedSeats

from .inference_services import (
    ExternalInferenceServiceRequest,
    ExternalInferenceUsageProjection,
    ExternalServiceResolver,
    InferenceServiceRequest,
    ManagedInferenceService,
    bind_inference_services,
)
from .native_judges import bind_native_judge_services, project_native_judge_usage

_DEFAULT_EVALUATION_BUDGET = EvaluationBudget()


def supervised_data_prepare_definition(
    operation: Callable[[RunContext, DatasetPrepareRequest], object] = prepare,
    *,
    definition_id: str = "data/canonicalize-supervised@1",
) -> JobDefinition:
    """Build the standard supervised dataset canonicalization job."""

    def run(context: RunContext, seats: ResolvedSeats) -> object:
        _seat(seats, "target", ExecutionTarget)
        data = _seat(seats, "dataset", SupervisedDataSource)
        if data.descriptor.kind != "supervised":
            raise TypeError("supervised data.prepare requires supervised data")
        return operation(context, DatasetPrepareRequest(data))

    return JobDefinition(
        definition_id,
        "data.prepare",
        {"dataset": SupervisedDataSource, "target": ExecutionTarget},
        run,
        "Validate and retain one canonical supervised dataset snapshot.",
        required_artifact_roles=("dataset",),
        selection_seats={"dataset": DatasetLoadPlan},
        static_validator=_validate_supervised_prepare_seats,
    )


def preference_data_prepare_definition(
    operation: Callable[[RunContext, DatasetPrepareRequest], object] = prepare,
    *,
    definition_id: str = "data/canonicalize-preference@1",
) -> JobDefinition:
    """Build the standard preference dataset canonicalization job."""

    def run(context: RunContext, seats: ResolvedSeats) -> object:
        _seat(seats, "target", ExecutionTarget)
        data = _seat(seats, "dataset", PreferenceDataSource)
        if data.descriptor.kind != "preference":
            raise TypeError("preference data.prepare requires preference data")
        return operation(context, DatasetPrepareRequest(data))

    return JobDefinition(
        definition_id,
        "data.prepare",
        {"dataset": PreferenceDataSource, "target": ExecutionTarget},
        run,
        "Validate and retain one canonical preference dataset snapshot.",
        required_artifact_roles=("dataset",),
        selection_seats={"dataset": DatasetLoadPlan},
        static_validator=_validate_preference_prepare_seats,
    )


def sft_definition(
    operation: Callable[[RunContext, SFTRequest], object] = sft,
    *,
    definition_id: str = "train/trl-sft@1",
    with_validation: bool = False,
) -> JobDefinition:
    def run(context: RunContext, seats: ResolvedSeats) -> object:
        model = _materialize_selected_model_variant(context, _seat(seats, "model", ModelVariant))
        return operation(
            context,
            SFTRequest(
                model=model,
                data=_seat(seats, "dataset", SupervisedDataSource),
                settings=_seat(seats, "settings", SFTSettings),
                training=_seat(seats, "training", TrainingBinding),
                resume_from=_recovery_checkpoint(context),
                validation_data=(_seat(seats, "validation_dataset", SupervisedDataSource) if with_validation else None),
            ),
        )

    seat_types: dict[str, type[object]] = {
        "model": ModelVariant,
        "dataset": SupervisedDataSource,
        "settings": SFTSettings,
        "training": TrainingBinding,
    }
    if with_validation:
        seat_types["validation_dataset"] = SupervisedDataSource
    selection_seats = {"dataset": DatasetLoadPlan}
    if with_validation:
        selection_seats["validation_dataset"] = DatasetLoadPlan
    return JobDefinition(
        definition_id,
        "train.sft",
        seat_types,
        run,
        "Render supervised examples and update the selected model with the configured SFT bindings.",
        required_artifact_roles=("model", "summary"),
        selection_seats=selection_seats,
        static_validator=_validate_supervised_dataset_seats,
    )


def dpo_definition(
    operation: Callable[[RunContext, DPORequest], object] = dpo,
    *,
    definition_id: str = "train/trl-dpo@1",
) -> JobDefinition:
    def run(context: RunContext, seats: ResolvedSeats) -> object:
        model = _materialize_selected_model_variant(context, _seat(seats, "model", ModelVariant))
        return operation(
            context,
            DPORequest(
                model=model,
                data=_seat(seats, "dataset", PreferenceDataSource),
                settings=_seat(seats, "settings", DPOSettings),
                training=_seat(seats, "training", TrainingBinding),
                resume_from=_recovery_checkpoint(context),
            ),
        )

    return JobDefinition(
        definition_id,
        "train.dpo",
        {
            "model": ModelVariant,
            "dataset": PreferenceDataSource,
            "settings": DPOSettings,
            "training": TrainingBinding,
        },
        run,
        "Optimize the selected policy from preference pairs using the configured DPO objective.",
        required_artifact_roles=("model", "summary"),
        selection_seats={"dataset": DatasetLoadPlan},
        static_validator=_validate_preference_dataset_seats,
    )


def grpo_definition(
    operation: Callable[[RunContext, GRPORequest], object] = grpo,
    *,
    tasks: Mapping[int, Any] | None = None,
    definition_id: str | None = None,
    judge_inference_seats: Mapping[str, tuple[str, int]] | None = None,
    judge_service_bindings: Mapping[str, str] | None = None,
    external_service_resolver: ExternalServiceResolver | None = None,
    projected_rewards: bool = False,
) -> JobDefinition:
    """GRPO-family training; ``projected_rewards`` adds the `reward_projection` seat.

    The projection names the trace values (success, harm, thinking tokens) that
    `GRPOSettings.outcome_reward` and `GRPOSettings.length_bonus` weight.
    """
    judge_seats = _judge_seats(judge_inference_seats)
    judge_services = _judge_service_bindings(judge_seats, judge_service_bindings)

    def run(context: RunContext, seats: ResolvedSeats) -> object:
        environment = _seat(seats, "environment", EnvironmentBinding)
        settings = _seat(seats, "settings", GRPOSettings)
        projection = _seat(seats, "reward_projection", RewardProjection) if projected_rewards else None
        service_requests = _judge_requests(
            context,
            seats,
            judge_seats,
            project_native_judge_usage(environment, _maximum_trajectories(settings), judge_services),
        )
        with bind_inference_services(
            context,
            service_requests,
            external_resolver=external_service_resolver,
        ) as services:
            with bind_native_judge_services(environment, services, judge_services) as bound_environment:
                policy, inference = _materialize_grpo_policy(
                    context,
                    _seat(seats, "model", ModelVariant),
                    _seat(seats, "rollout_inference", InferenceBinding),
                )
                request = build_verifiers_grpo_request(
                    policy=policy,
                    environment=bound_environment,
                    settings=settings,
                    training=_seat(seats, "training", TrainingBinding),
                    inference=inference,
                    trace_path=context.workspace / "training" / "grpo" / "verifiers-traces.jsonl",
                    run_id=context.run_id,
                    tasks=tasks,
                    reward_projection=projection,
                )
                return operation(
                    context,
                    replace(
                        request,
                        resume_from=_recovery_checkpoint(context),
                        curriculum_from=_curriculum_state(context),
                    ),
                )

    return JobDefinition(
        definition_id or ("train/grpo-projected@1" if projected_rewards else "train/trl-grpo@1"),
        "train.grpo",
        {
            "model": ModelVariant,
            "environment": EnvironmentBinding,
            "settings": GRPOSettings,
            "training": TrainingBinding,
            "rollout_inference": InferenceBinding,
            **({"reward_projection": RewardProjection} if projected_rewards else {}),
            **{seat: JudgeInferenceBinding for seat, _ in judge_seats.values()},
        },
        run,
        "Generate grouped Verifiers rollouts and update the selected policy with the selected GRPO-family objective.",
        required_artifact_roles=("model", "summary"),
        static_validator=_validate_online_rl_batch_seats,
    )


def _materialize_grpo_policy(
    context: RunContext,
    policy: ModelVariant,
    inference: InferenceBinding,
) -> tuple[ModelVariant, InferenceBinding]:
    """Resolve a stored adapter input before constructing an online-RL request.

    A catalog adapter reference identifies an artifact owned by the tracking
    provider; it is not a path that exists inside the worker. The execution
    runner declares it as ``model_adapter`` and materializes it before invoking
    the job definition. Keep both policy and inference bound to that local
    artifact so TRL and vLLM consume the same adapter weights.
    """

    if "model_adapter" in context.input_artifacts or "model_weights" in context.input_artifacts:
        policy = _materialize_selected_model_variant(context, policy)
        return policy, replace(inference, model=policy)
    if policy.form not in {"adapter", "peft-adapter"} or not isinstance(
        policy.artifact, (StoredArtifactRef, TrackioArtifactRef)
    ):
        return policy, inference
    policy = _materialize_selected_model_variant(context, policy)
    return policy, replace(inference, model=policy)


def distillation_definition(
    operation: Callable[[RunContext, OnPolicyDistillationRequest], object] = distill,
    *,
    tasks: Mapping[int, Any] | None = None,
    definition_id: str = "train/trl-distill@1",
) -> JobDefinition:
    def run(context: RunContext, seats: ResolvedSeats) -> object:
        student, rollout_inference = _materialize_selected_model(
            context,
            _seat(seats, "student", ModelVariant),
            _seat(seats, "rollout_inference", InferenceBinding),
        )
        teacher, teacher_inference = _materialize_selected_model(
            context,
            _seat(seats, "teacher", ModelVariant),
            _seat(seats, "teacher_inference", InferenceBinding),
            role="teacher",
        )
        request = build_verifiers_distillation_request(
            student=student,
            teacher=teacher,
            environment=_seat(seats, "environment", EnvironmentBinding),
            settings=_seat(seats, "settings", OnPolicyDistillationSettings),
            training=_seat(seats, "training", TrainingBinding),
            rollout_inference=rollout_inference,
            teacher_inference=teacher_inference,
            trace_path=context.workspace / "training" / "distill" / "verifiers-traces.jsonl",
            run_id=context.run_id,
            tasks=tasks,
        )
        return operation(context, replace(request, resume_from=_recovery_checkpoint(context)))

    return JobDefinition(
        definition_id,
        "train.distill",
        {
            "student": ModelVariant,
            "teacher": ModelVariant,
            "environment": EnvironmentBinding,
            "settings": OnPolicyDistillationSettings,
            "training": TrainingBinding,
            "rollout_inference": InferenceBinding,
            "teacher_inference": InferenceBinding,
        },
        run,
        "Generate fresh student rollouts, score with the teacher, and apply distillation.",
        required_artifact_roles=("model", "summary"),
        static_validator=_validate_verl_training_loop_seats,
    )


def sampo_definition(
    operation: Callable[[RunContext, SAMPORequest], object] = sampo,
    *,
    tasks: Mapping[int, Any] | None = None,
    definition_id: str | None = None,
    turn_rewards: bool = False,
    judge_inference_seats: Mapping[str, tuple[str, int]] | None = None,
    judge_service_bindings: Mapping[str, str] | None = None,
    external_service_resolver: ExternalServiceResolver | None = None,
) -> JobDefinition:
    judge_seats = _judge_seats(judge_inference_seats)
    judge_services = _judge_service_bindings(judge_seats, judge_service_bindings)

    def run(context: RunContext, seats: ResolvedSeats) -> object:
        environment = _seat(seats, "environment", EnvironmentBinding)
        settings = _seat(seats, "settings", SAMPOSettings)
        service_requests = _judge_requests(
            context,
            seats,
            judge_seats,
            project_native_judge_usage(environment, _maximum_trajectories(settings), judge_services),
        )
        with bind_inference_services(
            context,
            service_requests,
            external_resolver=external_service_resolver,
        ) as services:
            with bind_native_judge_services(
                environment,
                services,
                judge_services,
            ) as environment:
                projection = _seat(seats, "reward_projection", RewardProjection) if turn_rewards else None
                if projection is not None and projection.turn_reward_key is None:
                    raise ValueError("turn-reward SAMPO requires an explicit direct turn reward selection")
                request = build_verifiers_sampo_request(
                    policy=_materialize_selected_model_variant(context, _seat(seats, "model", ModelVariant)),
                    environment=environment,
                    settings=settings,
                    training=_seat(seats, "training", TrainingBinding),
                    inference=_seat(seats, "rollout_inference", InferenceBinding),
                    trace_path=context.workspace / "training" / "sampo" / "verifiers-traces.jsonl",
                    run_id=context.run_id,
                    tasks=tasks,
                    reward_projection=projection,
                )
                return operation(context, replace(request, resume_from=_recovery_checkpoint(context)))

    return JobDefinition(
        definition_id
        or ("train/sampo-turns@1" if turn_rewards else "train/sampo-judged@1" if judge_seats else "train/trl-sampo@1"),
        "train.sampo",
        {
            "model": ModelVariant,
            "environment": EnvironmentBinding,
            "settings": SAMPOSettings,
            "training": TrainingBinding,
            "rollout_inference": InferenceBinding,
            **({"reward_projection": RewardProjection} if turn_rewards else {}),
            **{seat: JudgeInferenceBinding for seat, _ in judge_seats.values()},
        },
        run,
        "Train a multi-turn tool policy with sequence clipping and hierarchical episode/turn advantages.",
        required_artifact_roles=("model", "summary"),
        static_validator=_validate_online_rl_batch_seats,
    )


def self_distillation_definition(
    operation: Callable[[RunContext, SelfDistillationRequest], object] = self_distill,
    *,
    tasks: Mapping[int, Any] | None = None,
    definition_id: str = "train/trl-self-distill@1",
) -> JobDefinition:
    """Round-based multi-turn self-distillation (SDPO): the policy's EMA or start adapter is the teacher."""

    def run(context: RunContext, seats: ResolvedSeats) -> object:
        policy, inference = _materialize_selected_model(
            context,
            _seat(seats, "model", ModelVariant),
            _seat(seats, "rollout_inference", InferenceBinding),
        )
        request = build_verifiers_self_distillation_request(
            policy=policy,
            environment=_seat(seats, "environment", EnvironmentBinding),
            settings=_seat(seats, "settings", SelfDistillationSettings),
            training=_seat(seats, "training", TrainingBinding),
            inference=inference,
            trace_path=context.workspace / "training" / "self_distill" / "verifiers-traces.jsonl",
            run_id=context.run_id,
            tasks=tasks,
        )
        return operation(context, replace(request, resume_from=_recovery_checkpoint(context)))

    return JobDefinition(
        definition_id,
        "train.self_distill",
        {
            "model": ModelVariant,
            "environment": EnvironmentBinding,
            "settings": SelfDistillationSettings,
            "training": TrainingBinding,
            "rollout_inference": InferenceBinding,
        },
        run,
        "Distil the policy toward its own privileged-context teacher adapter over fresh multi-turn rounds.",
        required_artifact_roles=("model", "summary"),
    )


def _judge_seats(selections: Mapping[str, tuple[str, int]] | None) -> dict[str, tuple[str, int]]:
    values = dict(selections or {})
    if len({seat for seat, _ in values.values()}) != len(values):
        raise ValueError("managed judge inference seats must be distinct")
    reserved = {"model", "environment", "settings", "reward_projection", "training", "rollout_inference"}
    if any(seat in reserved for seat, _ in values.values()):
        raise ValueError("managed judge inference seats cannot replace training seats")
    if any(not name or not seat or not 0 < port < 65536 for name, (seat, port) in values.items()):
        raise ValueError("managed judges require nonempty names/seats and valid ports")
    return values


def _judge_requests(
    context: RunContext,
    seats: ResolvedSeats,
    selected: Mapping[str, tuple[str, int]],
    usage: Mapping[str, ExternalInferenceUsageProjection],
) -> dict[str, InferenceServiceRequest]:
    requests: dict[str, InferenceServiceRequest] = {}
    for service_name, (seat, port) in selected.items():
        inference = _seat(seats, seat, JudgeInferenceBinding)
        if isinstance(inference, HostedInferenceBinding):
            requests[service_name] = ExternalInferenceServiceRequest(inference, usage[service_name])
            continue
        if not isinstance(inference, InferenceBinding):
            raise TypeError(f"judge service seat {seat!r} has an unsupported inference selection")
        _, inference = _materialize_selected_model(context, inference.model, inference, role=seat)
        requests[service_name] = ManagedInferenceService(ServeLaunchRequest(inference, port=port))
    return requests


def _maximum_trajectories(settings: GRPOSettings | SAMPOSettings | GDPOSettings | CAPOSettings) -> int:
    """Project the trainer's generic maximum trajectory consumption."""

    return (
        settings.loop.max_steps
        * settings.num_prompts_per_step
        * settings.num_generations
        * settings.max_collection_attempts
    )


def _judge_service_bindings(
    services: Mapping[str, tuple[str, int]],
    bindings: Mapping[str, str] | None,
) -> dict[str, str]:
    resolved = dict(bindings) if bindings is not None else {name: name for name in services}
    if any(not plugin or not service for plugin, service in resolved.items()):
        raise ValueError("judge plugin and service names cannot be empty")
    referenced = set(resolved.values())
    if referenced != set(services):
        raise ValueError("judge service bindings must reference every selected service exactly by name")
    return resolved


def structured_rl_definition(
    technique: Literal["gdpo", "capo"],
    *,
    tasks: Mapping[int, Any] | None = None,
    definition_id: str | None = None,
    operation: Callable[[RunContext, GDPORequest | CAPORequest], object] | None = None,
    judge_inference_seats: Mapping[str, tuple[str, int]] | None = None,
    judge_service_bindings: Mapping[str, str] | None = None,
    external_service_resolver: ExternalServiceResolver | None = None,
) -> JobDefinition:
    """Backend-neutral composition with an explicit, reproducible evidence selection."""
    if technique not in {"gdpo", "capo"}:
        raise ValueError("structured RL definition requires gdpo or capo")
    settings_type = GDPOSettings if technique == "gdpo" else CAPOSettings
    judge_seats = _judge_seats(judge_inference_seats)
    judge_services = _judge_service_bindings(judge_seats, judge_service_bindings)

    def run(context: RunContext, seats: ResolvedSeats) -> object:
        environment = _seat(seats, "environment", EnvironmentBinding)
        settings = _seat(seats, "settings", settings_type)
        service_requests = _judge_requests(
            context,
            seats,
            judge_seats,
            project_native_judge_usage(environment, _maximum_trajectories(settings), judge_services),
        )
        with bind_inference_services(
            context,
            service_requests,
            external_resolver=external_service_resolver,
        ) as services:
            with bind_native_judge_services(
                environment,
                services,
                judge_services,
            ) as environment:
                request = build_verifiers_structured_request(
                    policy=_materialize_selected_model_variant(context, _seat(seats, "model", ModelVariant)),
                    environment=environment,
                    settings=settings,
                    reward_projection=_seat(seats, "reward_projection", RewardProjection),
                    training=_seat(seats, "training", TrainingBinding),
                    inference=_seat(seats, "rollout_inference", InferenceBinding),
                    trace_path=context.workspace / "training" / technique / "verifiers-traces.jsonl",
                    run_id=context.run_id,
                    tasks=tasks,
                )
                request = replace(request, resume_from=_recovery_checkpoint(context))
                if operation is not None:
                    return operation(context, request)
                return gdpo(context, request) if isinstance(request, GDPORequest) else capo(context, request)

    return JobDefinition(
        definition_id or f"train/{technique}{'-judged' if judge_seats else ''}@1",
        "train.gdpo" if technique == "gdpo" else "train.capo",
        {
            "model": ModelVariant,
            "environment": EnvironmentBinding,
            "settings": settings_type,
            "reward_projection": RewardProjection,
            "training": TrainingBinding,
            "rollout_inference": InferenceBinding,
            **{seat: JudgeInferenceBinding for seat, _ in judge_seats.values()},
        },
        run,
        "Train from explicitly selected retained outcome and process evidence.",
        required_artifact_roles=("model", "summary"),
        static_validator=_validate_verl_training_loop_seats,
    )


def serve_benchmark_definition(
    operation: Callable[[RunContext, ServeBenchmarkRequest], object] = benchmark,
    *,
    definition_id: str = "serve/vllm-benchmark@1",
) -> JobDefinition:
    def run(context: RunContext, seats: ResolvedSeats) -> object:
        model = _seat(seats, "model", ModelVariant)
        inference = _seat(seats, "screen_inference", InferenceBinding)
        model, inference = _materialize_selected_model(context, model, inference)
        if inference.model != model:
            raise ValueError("serve benchmark model conflicts with its inference binding")
        return operation(
            context,
            ServeBenchmarkRequest(
                inference,
                _seat(seats, "workload", Workload),
                _seat(seats, "target", ExecutionTarget),
            ),
        )

    return JobDefinition(
        definition_id,
        "serve.benchmark",
        {
            "model": ModelVariant,
            "screen_inference": InferenceBinding,
            "workload": Workload,
            "target": ExecutionTarget,
        },
        run,
        "Measure a bounded serving workload on the selected execution target.",
        required_artifact_roles=("benchmark",),
    )


def _serve_smoke(context: RunContext, request: ServeLaunchRequest) -> ProbeResult:
    with launch(context, request) as endpoint:
        return probe(context, endpoint)


def _materialize_selected_model(
    context: RunContext,
    model: ModelVariant,
    inference: InferenceBinding,
    *,
    role: str = "model",
) -> tuple[ModelVariant, InferenceBinding]:
    """Use a run-selected model view while retaining the catalog interface facts."""

    model = _materialize_selected_model_variant(context, model, role=role)
    return model, replace(inference, model=model)


def _materialize_selected_model_variant(
    context: RunContext,
    model: ModelVariant,
    *,
    role: str = "model",
) -> ModelVariant:
    """Materialize only the artifact explicitly assigned to this model role."""

    adapter_name = "model_adapter" if role == "model" else f"{role}_adapter"
    weights_name = "model_weights" if role == "model" else f"{role}_weights"
    input_name = (
        adapter_name
        if adapter_name in context.input_artifacts
        else (weights_name if weights_name in context.input_artifacts else None)
    )
    if input_name is None:
        if model.form not in {"adapter", "peft-adapter"} or not isinstance(
            model.artifact, (StoredArtifactRef, TrackioArtifactRef)
        ):
            return model
        input_name = adapter_name
    local = context.input_artifact(input_name)
    form = "adapter" if input_name == adapter_name else "full-finetuned"
    return replace(
        model,
        artifact=local,
        form=form,
        revision=None,
        digest=local.digest,
        parent=(model.parent or model.id) if form == "adapter" else model.parent,
    )


def serve_smoke_definition(
    operation: Callable[[RunContext, ServeLaunchRequest], object] = _serve_smoke,
    *,
    definition_id: str = "serve/vllm-smoke@1",
) -> JobDefinition:
    def run(context: RunContext, seats: ResolvedSeats) -> object:
        model, inference = _materialize_selected_model(
            context,
            _seat(seats, "inference", InferenceBinding).model,
            _seat(seats, "inference", InferenceBinding),
        )
        del model
        return operation(context, ServeLaunchRequest(inference))

    return JobDefinition(
        definition_id,
        "serve.smoke",
        {"inference": InferenceBinding},
        run,
        "Launch the selected inference binding and execute a health probe.",
    )


def _serve_generation_smoke(context: RunContext, request: ServeLaunchRequest) -> GenerationResult:
    model = request.inference.model
    max_tokens = request.inference.sampling.get("max_tokens", 128)
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool):
        raise ValueError("generation smoke inference max_tokens must be an integer")
    with launch(context, request) as endpoint:
        health = probe(context, endpoint)
        if not health.model_available:
            raise RuntimeError(f"launched endpoint does not expose {endpoint.model!r}")
        result = generate(
            context,
            GenerationRequest(
                endpoint=endpoint,
                messages=({"role": "user", "content": "What is 2 + 2? Answer concisely."},),
                max_tokens=max_tokens,
            ),
            model,
        )
        if not result.content.strip():
            raise RuntimeError(f"generation smoke produced no final answer (finish_reason={result.finish_reason!r})")
        return result


def serve_generation_smoke_definition(
    operation: Callable[[RunContext, ServeLaunchRequest], object] = _serve_generation_smoke,
    *,
    definition_id: str = "serve/vllm-generation-smoke@1",
) -> JobDefinition:
    """Launch an inference binding and require one nonempty text completion."""

    def run(context: RunContext, seats: ResolvedSeats) -> object:
        inference = _seat(seats, "inference", InferenceBinding)
        _model, inference = _materialize_selected_model(context, inference.model, inference)
        return operation(context, ServeLaunchRequest(inference))

    return JobDefinition(
        definition_id,
        "serve.smoke",
        {"inference": InferenceBinding},
        run,
        "Launch the selected inference binding and require one nonempty text completion.",
    )


def general_evaluation_definition(
    operation: Callable[[RunContext, EvaluateRequest], object] = general,
    *,
    budget: EvaluationBudget = _DEFAULT_EVALUATION_BUDGET,
    definition_id: str = "eval/verifiers-general@1",
) -> JobDefinition:
    def run(context: RunContext, seats: ResolvedSeats) -> object:
        request = _evaluation_request(seats, budget=budget)
        return operation(context, request)

    return _evaluation_job(
        definition_id,
        "eval.general",
        run,
        "Run one general Verifiers evaluation cell against its declared endpoint.",
    )


def remote_evaluation_definition(
    operation: Callable[[RunContext, EvaluateRequest], object] | None = None,
    *,
    budget: EvaluationBudget = _DEFAULT_EVALUATION_BUDGET,
    kind: Literal["eval.general", "eval.domain"] = "eval.general",
    definition_id: str = "eval/verifiers-remote-general@1",
) -> JobDefinition:
    """Run one Verifiers cell through an externally owned remote-policy binding."""

    def run(context: RunContext, seats: ResolvedSeats) -> object:
        binding = _seat(seats, "remote_evaluation", RemoteEvaluationBinding)
        plan = _seat(seats, "evaluation_plan", EvaluationPlan)
        environment = _seat(seats, "environment", EnvironmentBinding)
        if plan.environment(environment.id) != environment:
            raise ValueError("evaluation environment is not a cell in the selected plan")
        request = EvaluateRequest(
            model=binding.policy,
            plan=plan,
            inference=binding,
            target=_seat(seats, "target", ExecutionTarget),
            endpoint=None,
            environment_id=environment.id,
            context_window=binding.policy.context_window,
            budget=budget,
        )
        active = operation or (general if kind == "eval.general" else domain)
        return active(context, request)

    return JobDefinition(
        definition_id,
        kind,
        {
            "remote_evaluation": RemoteEvaluationBinding,
            "target": ExecutionTarget,
            "evaluation_plan": EvaluationPlan,
            "environment": EnvironmentBinding,
        },
        run,
        "Run one Verifiers evaluation cell through a declared external OpenAI-compatible service.",
        required_artifact_roles=("evaluation",),
    )


def _managed_evaluation(
    context: RunContext,
    launch_request: ServeLaunchRequest,
    request: EvaluateRequest,
) -> EvaluationResult:
    with launch(context, launch_request) as endpoint:
        live = replace(
            request,
            endpoint=EvaluationEndpoint(endpoint.base_url, endpoint.model),
        )
        return general(context, live) if live.plan.kind == "general" else domain(context, live)


def managed_evaluation_definition(
    operation: Callable[[RunContext, ServeLaunchRequest, EvaluateRequest], object] = _managed_evaluation,
    *,
    budget: EvaluationBudget = _DEFAULT_EVALUATION_BUDGET,
    kind: Literal["eval.general", "eval.domain"] = "eval.domain",
    definition_id: str = "eval/verifiers-managed@1",
) -> JobDefinition:
    def run(context: RunContext, seats: ResolvedSeats) -> object:
        request = _evaluation_request(seats, budget=budget, materialize_model=context)
        if not isinstance(request.inference, InferenceBinding):
            raise AssertionError("managed evaluation requires a local inference binding")
        return operation(context, ServeLaunchRequest(request.inference), request)

    return _evaluation_job(
        definition_id,
        kind,
        run,
        "Launch the selected model and run its managed Verifiers evaluation cell.",
    )


def managed_general_evaluation_definition(
    operation: Callable[[RunContext, ServeLaunchRequest, EvaluateRequest], object] = _managed_evaluation,
    *,
    budget: EvaluationBudget = _DEFAULT_EVALUATION_BUDGET,
    definition_id: str = "eval/verifiers-managed-general@1",
) -> JobDefinition:
    """Build a self-contained general-evaluation cell with a managed endpoint."""

    return managed_evaluation_definition(
        operation,
        budget=budget,
        kind="eval.general",
        definition_id=definition_id,
    )


def model_transform_definition(
    operation: Callable[[RunContext, TransformRequest], TransformResult] | None = None,
    *,
    definition_id: str = "model/llm-compressor@2",
) -> JobDefinition:
    def default_operation(context: RunContext, request: TransformRequest) -> TransformResult:
        return transform(context, request, runner=run_llm_compressor)

    selected_operation = operation or default_operation

    def run(context: RunContext, seats: ResolvedSeats) -> TransformResult:
        model = _seat(seats, "model", ModelVariant)
        plan = _seat(seats, "quantization", QuantizationPlan)
        output_suffix = plan.id.rsplit("/", maxsplit=1)[-1].replace("@", "-")
        return selected_operation(
            context,
            TransformRequest(
                model=model,
                plan=plan,
                target=_seat(seats, "target", ExecutionTarget),
                output_id=f"{model.id}/quantized-{output_suffix}",
            ),
        )

    return JobDefinition(
        definition_id,
        "model.transform",
        {
            "model": ModelVariant,
            "quantization": QuantizationPlan,
            "target": ExecutionTarget,
        },
        run,
        "Transform the selected foundation model into an immutable derived variant.",
        required_artifact_roles=("model",),
    )


def standard_definitions() -> dict[str, JobDefinition]:
    """Return the immutable standard definition registry."""

    definitions = (
        supervised_data_prepare_definition(),
        preference_data_prepare_definition(),
        sft_definition(),
        dpo_definition(),
        grpo_definition(),
        grpo_definition(
            definition_id="train/grpo-family-judged@1",
            judge_inference_seats={"quality": ("judge_inference", 8123)},
        ),
        grpo_definition(projected_rewards=True),
        sampo_definition(),
        sampo_definition(turn_rewards=True),
        structured_rl_definition("gdpo"),
        structured_rl_definition("capo"),
        distillation_definition(),
        self_distillation_definition(),
        serve_benchmark_definition(),
        serve_smoke_definition(),
        serve_generation_smoke_definition(),
        general_evaluation_definition(),
        remote_evaluation_definition(),
        managed_evaluation_definition(),
        managed_general_evaluation_definition(),
        model_transform_definition(),
    )
    registry = {definition.id: definition for definition in definitions}
    if len(registry) != len(definitions):
        raise AssertionError("standard job definition ids must be unique")
    return registry


def _evaluation_job(
    definition_id: str,
    kind: Literal["eval.general", "eval.domain"],
    operation: Callable[[RunContext, ResolvedSeats], object],
    description: str,
) -> JobDefinition:
    return JobDefinition(
        definition_id,
        kind,
        {
            "model": ModelVariant,
            "evaluation_inference": InferenceBinding,
            "target": ExecutionTarget,
            "evaluation_plan": EvaluationPlan,
            "environment": EnvironmentBinding,
        },
        operation,
        description,
        required_artifact_roles=("evaluation",),
    )


def _evaluation_request(
    seats: ResolvedSeats,
    *,
    budget: EvaluationBudget,
    materialize_model: RunContext | None = None,
) -> EvaluateRequest:
    model = _seat(seats, "model", ModelVariant)
    inference = _seat(seats, "evaluation_inference", InferenceBinding)
    if materialize_model is not None and (
        "model_adapter" in materialize_model.input_artifacts
        or "model_weights" in materialize_model.input_artifacts
        or isinstance(model.artifact, (StoredArtifactRef, TrackioArtifactRef))
    ):
        input_name = (
            "model_adapter"
            if "model_adapter" in materialize_model.input_artifacts or model.form in {"adapter", "peft-adapter"}
            else "model_weights"
        )
        local = materialize_model.input_artifact(input_name)
        form = "adapter" if input_name == "model_adapter" else "full-finetuned"
        model = replace(model, artifact=local, form=form, revision=None, digest=local.digest)
        inference = replace(inference, model=model)
    plan = _seat(seats, "evaluation_plan", EvaluationPlan)
    environment = _seat(seats, "environment", EnvironmentBinding)
    if plan.environment(environment.id) != environment:
        raise ValueError("evaluation environment is not a cell in the selected plan")
    launch_request = ServeLaunchRequest(inference)
    context_window = inference.engine.get("max_model_len")
    if not isinstance(context_window, int):
        context_window = model.capabilities.native_context_window
    return EvaluateRequest(
        model=model,
        plan=plan,
        inference=inference,
        target=_seat(seats, "target", ExecutionTarget),
        endpoint=EvaluationEndpoint(launch_request.endpoint.base_url, launch_request.endpoint.model),
        environment_id=environment.id,
        context_window=context_window,
        budget=budget,
    )


def _validate_supervised_dataset_seats(seats: ResolvedSeats) -> None:
    for name in ("dataset", "validation_dataset"):
        plan = seats.get(name)
        if isinstance(plan, DatasetLoadPlan) and plan.kind != "supervised":
            raise ContractError(f"SFT seat {name!r} requires a supervised dataset plan")


def _validate_supervised_prepare_seats(seats: ResolvedSeats) -> None:
    plan = seats.get("dataset")
    if isinstance(plan, DatasetLoadPlan) and plan.kind != "supervised":
        raise ContractError("supervised data.prepare seat 'dataset' requires a supervised dataset plan")


def _validate_preference_dataset_seats(seats: ResolvedSeats) -> None:
    plan = seats.get("dataset")
    if isinstance(plan, DatasetLoadPlan) and plan.kind != "preference":
        raise ContractError("DPO seat 'dataset' requires a preference dataset plan")


def _validate_preference_prepare_seats(seats: ResolvedSeats) -> None:
    plan = seats.get("dataset")
    if isinstance(plan, DatasetLoadPlan) and plan.kind != "preference":
        raise ContractError("preference data.prepare seat 'dataset' requires a preference dataset plan")


def _validate_online_rl_batch_seats(seats: ResolvedSeats) -> None:
    settings = seats["settings"]
    if not isinstance(settings, GRPOSettings | SAMPOSettings):
        raise TypeError("resolved seat 'settings' has the wrong type")
    training = _seat(seats, "training", TrainingBinding)
    if isinstance(settings, GRPOSettings) and training.backend.split("@", 1)[0] == "verl":
        unsupported = verl_grpo_settings_problem(settings)
        if unsupported is not None:
            raise ContractError(unsupported)
    _validate_verl_training_loop(settings, training)
    expected_batch = settings.num_prompts_per_step * settings.num_generations
    global_batch = training.runtime.global_batch_size
    if isinstance(global_batch, int) and global_batch != expected_batch:
        raise ContractError("training global batch must equal prompt groups times generations")
    inference = _seat(seats, "rollout_inference", InferenceBinding)
    try:
        validate_verifiers_policy_sampling(
            _seat(seats, "environment", EnvironmentBinding),
            inference,
            settings.max_completion_length,
        )
    except ValueError as error:
        raise ContractError(f"online-RL sampling policy is inconsistent: {error}") from error
    declared_completion_length = inference.sampling.get("max_tokens")
    if declared_completion_length is not None and declared_completion_length != settings.max_completion_length:
        raise ContractError("online-RL inference sampling max_tokens must equal settings max_completion_length")
    context_window = inference.engine.get("max_model_len", inference.model.capabilities.native_context_window)
    if not isinstance(context_window, int):
        raise ContractError("online-RL inference max_model_len must be an integer")
    requested_context = settings.max_prompt_length + settings.max_completion_length
    if requested_context > context_window:
        raise ContractError(
            "online-RL prompt and completion budgets exceed rollout inference max_model_len: "
            f"{settings.max_prompt_length} + {settings.max_completion_length} > {context_window}"
        )

    _validate_task_supply(settings, seats.get("environment"), seats.get("training"))
    _validate_oversampled_round_capacity(settings, training, inference, seats.get("environment"))
    model = seats.get("model")
    if isinstance(model, ModelVariant):
        # A run-selected starting model (--model-from-run) is checked again when the
        # backend builds its request.
        problem = kl_reference_problem(training.backend, settings.beta, settings.kl_reference, model.form)
        if problem is not None:
            raise ContractError(problem)


def _validate_verl_training_loop_seats(seats: ResolvedSeats) -> None:
    """Static check for veRL-capable jobs without online-RL batch seats (distillation, GDPO, CAPO)."""

    settings = seats.get("settings")
    training = seats.get("training")
    if isinstance(training, TrainingBinding) and settings is not None:
        _validate_verl_training_loop(settings, training)


def _validate_verl_training_loop(settings: object, training: TrainingBinding) -> None:
    """Reject training-loop settings the veRL backend cannot run exactly as selected."""

    if training.backend.split("@", 1)[0] != "verl":
        return
    loop = getattr(settings, "loop", None)
    prompts = getattr(settings, "num_prompts_per_step", None)
    generations = getattr(settings, "num_generations", None)
    if not isinstance(loop, TrainingLoop) or not isinstance(prompts, int) or not isinstance(generations, int):
        return
    world_size = training.target.placement.get("world_size", 1)
    if not isinstance(world_size, int) or world_size < 1:
        raise ContractError("veRL training target world_size must be a positive integer")
    problem = verl_training_loop_problem(loop, rows_per_update=prompts * generations, world_size=world_size)
    if problem is not None:
        raise ContractError(problem)


def _validate_task_supply(
    settings: GRPOSettings | SAMPOSettings,
    environment: object | None,
    training: object | None,
) -> None:
    """Check the environment can fill the candidate reservation and carries the curriculum field."""

    refill = (
        settings.refill_sampling
        if isinstance(settings, SAMPOSettings)
        else settings.active_sampling or getattr(settings, "dynamic_sampling", None)
    )
    num_tasks = getattr(environment, "num_tasks", None)
    reserved = settings.num_prompts_per_step * (refill.max_candidate_batches if refill is not None else 1)
    backend = str(getattr(training, "backend", ""))
    held = backend.startswith("trl@") or (backend.startswith("verl@") and refill is not None)
    if held and isinstance(num_tasks, int) and num_tasks < reserved:
        # TRL reserves every candidate prompt of an update up front and drops an incomplete
        # reservation, so a smaller environment yields no batch and the trainer does no step.
        # veRL's bounded refill pool would instead run into the next epoch and repeat tasks
        # within an update, so it is held to TRL's rule; without a refill pool veRL cycles a
        # smaller dataset deterministically.
        raise ContractError(
            f"environment has {num_tasks} tasks but each update reserves {reserved} candidate prompts "
            f"({settings.num_prompts_per_step} per step x {reserved // settings.num_prompts_per_step} candidate "
            "batches); lower max_candidate_batches or prompts per step"
        )
    curriculum = settings.adaptive_curriculum
    if curriculum is not None and environment is not None:
        observation = getattr(environment, "observation", None)
        facets = {str(facet.field) for facet in getattr(observation, "facets", ())}
        if curriculum.class_field not in facets:
            raise ContractError(
                f"adaptive curriculum class field {curriculum.class_field!r} must be an observation facet "
                "of the environment, so every task row carries it"
            )


def _validate_oversampled_round_capacity(
    settings: GRPOSettings | SAMPOSettings,
    training: TrainingBinding,
    inference: InferenceBinding,
    environment: object | None,
) -> None:
    """Reject an oversampled first active-sampling round that the rollout topology cannot run at once."""

    active = settings.active_sampling
    if active is None or (active.oversample == 0 and active.oversample_refill == 0):
        return
    backend = training.backend.split("@", 1)[0]
    if backend not in {"trl", "verl"}:
        raise ContractError(
            "active_sampling oversample and oversample_refill are implemented by the TRL and veRL backends, "
            f"not {training.backend}"
        )
    vllm_limit = None
    if inference.backend.split("@", 1)[0] == "vllm":
        declared = inference.engine.get("max_num_seqs")
        tensor_parallel = inference.engine.get("tensor_parallel_size", 1)
        if backend == "verl":
            # The veRL worker defaults each engine to one prompt group of sequences.
            default = settings.num_generations
        else:
            # TRL's colocated default admits one generation batch per process: the
            # per-device batch times tensor parallelism times steps per generation.
            default = settings.loop.per_device_batch_size * settings.loop.gradient_accumulation_steps
            default *= tensor_parallel if isinstance(tensor_parallel, int) else 1
        vllm_limit = declared if isinstance(declared, int) else default
    execution = training.backend_options.get("rollout_execution")
    worker_slots = None
    if isinstance(execution, Mapping):
        workers, episodes = execution.get("env_workers"), execution.get("episodes_per_worker")
        if isinstance(workers, int) and isinstance(episodes, int):
            worker_slots = (workers, episodes)
    error = oversampled_round_capacity_error(
        num_prompts_per_step=settings.num_prompts_per_step,
        num_generations=settings.num_generations,
        oversample=active.oversample,
        vllm_max_num_seqs=vllm_limit,
        environment_max_concurrent=(
            environment.max_concurrent if isinstance(environment, EnvironmentBinding) else None
        ),
        worker_slots=worker_slots,
    )
    if error is not None:
        raise ContractError(error)


def _recovery_checkpoint(context: RunContext) -> LocalArtifactRef | None:
    """Return explicitly materialized trainer state without treating it as a model selection."""

    return context.input_artifacts.get("recovery_checkpoint")


def _curriculum_state(context: RunContext) -> LocalArtifactRef | None:
    """Return another run's published adaptive-curriculum-state for a curriculum warm start."""

    return context.input_artifacts.get("curriculum_state")


def _seat[SelectionT: object](
    seats: ResolvedSeats,
    name: str,
    expected: type[SelectionT],
) -> SelectionT:
    value = seats[name]
    if not isinstance(value, expected):
        raise TypeError(f"resolved seat {name!r} has the wrong type")
    return value


__all__ = [
    "distillation_definition",
    "dpo_definition",
    "general_evaluation_definition",
    "grpo_definition",
    "sampo_definition",
    "self_distillation_definition",
    "structured_rl_definition",
    "managed_evaluation_definition",
    "managed_general_evaluation_definition",
    "model_transform_definition",
    "preference_data_prepare_definition",
    "serve_benchmark_definition",
    "serve_smoke_definition",
    "serve_generation_smoke_definition",
    "sft_definition",
    "standard_definitions",
    "supervised_data_prepare_definition",
]
