"""TRL online policy optimization over task-neutral rollout prompts and rewards."""

from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path
from typing import Any, cast

from posttrain.common import LocalArtifactRef, ProducedArtifact, RunContext
from posttrain.common.cuda import TorchModule, activate_cuda_toolkit

from ...adaptive_curriculum import digest_curriculum_state
from ...grpo_observations import GRPOObservationFeatures
from ...requests import CAPORequest, GDPORequest, GRPORequest, SAMPORequest
from .cancellation import (
    UpdateBoundary,
    retain_checkpoint_after_interruption,
    update_boundary_callback_type,
    update_boundary_trainer_type,
)
from .common import (
    BackendTrainingResult,
    CheckpointPublisher,
    callback_type,
    checkpoint_callback_type,
    emit_parameter_counts,
    emit_runtime_versions,
    finish_training,
    framework_imports,
    load_tokenizer,
    load_trainable_model,
    trainer_lifecycle,
)
from .parameter_offload import TrainerOffload, parameter_offload_trainer_type
from .policy_config import (
    _configure_batch_invariance,
    _configure_liger_loss,
    _configure_torch_compile,
    _configure_training_determinism,
    _online_rl_arguments,
    _online_rl_runtime_attributes,
    _resolved_precision,
    validate_oversampled_round_capacity,
)
from .policy_curriculum import (
    AdaptiveCurriculumRuntime as _AdaptiveCurriculumRuntime,
)
from .policy_curriculum import (
    adaptive_curriculum_trainer_type as _adaptive_curriculum_trainer_type,
)
from .policy_probe import PostUpdateProbe
from .policy_rollouts import (
    reward_functions as _reward_functions,
)
from .policy_rollouts import (
    rollout_function as _rollout_function,
)
from .policy_rollouts import (
    technique as _technique,
)
from .policy_telemetry import (
    ActorUpdateTelemetry as _ActorUpdateTelemetry,
)
from .policy_telemetry import (
    actor_update_callback_type as _actor_update_callback_type,
)
from .policy_telemetry import (
    actor_update_trainer_type as _actor_update_trainer_type,
)
from .policy_telemetry import (
    native_trainer_record,
)
from .policy_telemetry import (
    normalize_live_metrics as _normalize_live_grpo_metrics,
)
from .precision_runtime import (
    LossScaleMonitor,
    apply_initial_loss_scale,
    float32_logprob_trainer_type,
    loss_scale_callback_type,
    require_float32_trainable_parameters,
    upcast_logits_to_float32,
)
from .update_totals import RolloutUpdateTotals, update_totals_callback_type


def run_grpo(
    context: RunContext,
    request: GRPORequest,
    output_dir: Path,
) -> BackendTrainingResult:
    return _run_online_rl(context, request, output_dir)


def run_sampo(
    context: RunContext,
    request: SAMPORequest,
    output_dir: Path,
) -> BackendTrainingResult:
    return _run_online_rl(context, request, output_dir)


def run_structured_rl(
    context: RunContext,
    request: GDPORequest | CAPORequest,
    output_dir: Path,
) -> BackendTrainingResult:
    return _run_online_rl(context, request, output_dir)


def _run_online_rl(
    context: RunContext,
    request: GRPORequest | SAMPORequest | GDPORequest | CAPORequest,
    output_dir: Path,
) -> BackendTrainingResult:
    resolved_selection = request.settings.policy_updates is not None
    if resolved_selection:
        from .policy_job import validate_resolved_job

        validate_resolved_job(request)
    reward_contract = None
    if isinstance(request, GDPORequest | CAPORequest) or (
        isinstance(request, SAMPORequest) and getattr(request.bridge, "reward_projection", None) is not None
    ):
        from ...reward_recovery import reward_contract_digest, validate_reward_recovery

        reward_contract = reward_contract_digest(request)
        if request.resume_from is not None:
            validate_reward_recovery(request.resume_from.path, reward_contract)
    _configure_torch_compile(request.inference.engine)
    _configure_batch_invariance(request.inference.engine)
    if request.inference.backend.split("@", 1)[0] == "vllm":
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("PyTorch is not installed; install posttrain-train[trl-vllm]") from error
        activate_cuda_toolkit(cast(TorchModule, torch))
    try:
        from trl.trainer.grpo_config import GRPOConfig  # pyright: ignore[reportMissingImports]
        from trl.trainer.grpo_trainer import GRPOTrainer  # pyright: ignore[reportMissingImports]
        from trl.trainer.olmo3_grpo_config import Olmo3GRPOConfig  # pyright: ignore[reportMissingImports]
    except ImportError as error:
        raise RuntimeError("install posttrain-train with the trl extra") from error

    imports = framework_imports()
    _configure_training_determinism(request)
    if resolved_selection:
        # Native Trainer initialization happens after loading/attaching PEFT.
        # Seed that earlier random adapter initialization as part of this job.
        imports["set_seed"](request.settings.loop.seed)
    emit_runtime_versions(context, imports)
    precision = _resolved_precision(request)
    with context.phase("model_loading", {"backend": "trl"}):
        tokenizer = load_tokenizer(request.policy, imports)
        model = load_trainable_model(
            request.policy,
            request.training.update,
            request.settings.loop,
            imports,
            model_dtype=precision.model_load_dtype,
        )
        if precision.training == "fp16":
            require_float32_trainable_parameters(model)
        if precision.logits_float32:
            upcast_logits_to_float32(model)
    rows = []
    template_kwargs = request.policy.conversation.reasoning_mode(request.training.renderer.reasoning_mode).kwargs()
    for example in request.bridge.dataset.examples:
        prompt = [{"role": "user", "content": example.prompt}]
        rendered = tokenizer.apply_chat_template(
            prompt,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
            **template_kwargs,
        )
        if not isinstance(rendered, list) or any(not isinstance(token_id, int) for token_id in rendered):
            raise TypeError("chat template must return one flat token-id list")
        if len(rendered) > request.settings.max_prompt_length:
            raise ValueError(
                f"rollout example {example.id!r} has {len(rendered)} prompt tokens; "
                f"settings permit {request.settings.max_prompt_length}"
            )
        rows.append({"prompt": prompt, "example_id": example.id, **dict(example.metadata)})
    dataset = imports["Dataset"].from_list(rows)
    emit_parameter_counts(context, model, request.training.update)
    arguments = _online_rl_arguments(request, output_dir, template_kwargs)
    if resolved_selection:
        arguments = resolved_native_arguments(arguments)
    observation_features = _observation_features(request)
    technique = _technique(request)
    config_type = (
        Olmo3GRPOConfig if isinstance(request, GRPORequest) and request.settings.algorithm == "olmo3" else GRPOConfig
    )
    context.event("grpo_runtime_resolved", _online_rl_runtime_attributes(request))
    actor_update = _ActorUpdateTelemetry(context)
    probe_rows = request.training.backend_options.get("post_update_probe_rows", 0)
    if isinstance(probe_rows, bool) or not isinstance(probe_rows, int) or not 0 <= probe_rows <= 16:
        raise ValueError("post_update_probe_rows must be an integer between 0 and 16")
    probe = PostUpdateProbe(context, probe_rows) if probe_rows else None
    loss_scale = LossScaleMonitor(context)
    rollout_totals = RolloutUpdateTotals(context)
    trainer_type = GRPOTrainer if resolved_selection else _actor_update_trainer_type(GRPOTrainer, actor_update, probe)
    if precision.training == "fp16":
        trainer_type = float32_logprob_trainer_type(trainer_type)
    curriculum = None
    if isinstance(request, GRPORequest | SAMPORequest) and request.settings.adaptive_curriculum is not None:
        # SAMPO requests carry no curriculum warm start; the controller starts cold.
        curriculum_from = request.curriculum_from if isinstance(request, GRPORequest) else None
        curriculum = _AdaptiveCurriculumRuntime(
            context,
            rows,
            request.settings.adaptive_curriculum,
            num_generations=request.settings.num_generations,
            state_dir=output_dir.parent / "adaptive-curriculum",
            resume_checkpoint=request.resume_from.path if request.resume_from is not None else None,
            warm_start_state_dir=curriculum_from.path if curriculum_from is not None else None,
        )
        if not resolved_selection:
            # The resolved job asks the curriculum for each collection round instead.
            trainer_type = _adaptive_curriculum_trainer_type(trainer_type, curriculum)
    # A host cancellation lands between optimizer updates, and the last completed
    # update is saved as a checkpoint before the run finalizes as cancelled.
    update_boundary = UpdateBoundary(controller_state=curriculum.capture_state if curriculum is not None else None)
    trainer_type = update_boundary_trainer_type(trainer_type, update_boundary)
    runtime = request.training.runtime
    offload = None
    if runtime.parameter_offload or runtime.optimizer_offload:
        offload = TrainerOffload(
            imports["torch"],
            parameters=runtime.parameter_offload,
            optimizer_state=runtime.optimizer_offload,
            context=context,
        )
    resolved_job = None
    if resolved_selection:
        from .policy_job import ResolvedTRLJob, job_identity
        from .policy_updates import resolved_policy_trainer_type

        runtime_identity, template_revision = job_identity(request, tokenizer, GRPOTrainer)
        retries = request.training.backend_options.get("resolved_max_overflow_retries", 0)
        if type(retries) is not int or retries < 0:
            raise ValueError("resolved_max_overflow_retries must be a nonnegative integer")
        resolved_job = ResolvedTRLJob(
            context,
            request,
            tokenizer,
            rows,
            runtime_identity,
            template_revision,
            arguments["temperature"],
            rollout_totals,
            retries,
            curriculum=curriculum,
        )
        dataset = imports["Dataset"].from_list(
            [{"resolved_update": index} for index in range(request.settings.loop.max_steps)]
        )
        trainer_type = resolved_policy_trainer_type(
            trainer_type, resolved_job.run, recovery_runtime_identity=runtime_identity
        )
        context.event(
            "resolved_policy_job_configured",
            {
                "backend": "trl",
                "runtime_identity": runtime_identity,
                "template_revision": template_revision,
                "score_contract": "posttrain.causal-text-tempered-logsoftmax-fp32@1",
                "max_overflow_retries": retries,
            },
        )
    checkpoint_publisher = CheckpointPublisher(
        context,
        model=request.policy,
        technique=technique,
        settings=request.settings,
        update=request.training.update,
        workspace=output_dir.parent,
        reward_contract=reward_contract,
        checkpoint_state_writer=curriculum.checkpoint if curriculum is not None else None,
    )
    checkpoint_callback = checkpoint_callback_type(
        context,
        imports,
        model=request.policy,
        technique=technique,
        settings=request.settings,
        update=request.training.update,
        workspace=output_dir.parent,
        publisher=checkpoint_publisher,
    )()
    callbacks = [
        # Opens the atomic update span at on_pre_optimizer_step (cancel checkpoint).
        update_boundary_callback_type(imports, update_boundary)(),
        # Before the metrics callback, so the scaler state of a step is known before its metrics are logged.
        loss_scale_callback_type(imports, loss_scale)(),
        callback_type(
            context,
            imports,
            metric_normalizer=loss_scale.finite_grad_norm(
                lambda step, native: _normalize_live_grpo_metrics(
                    step,
                    native_trainer_record(
                        native, resolved=resolved_job is not None, sampo=isinstance(request, SAMPORequest)
                    ),
                    observation_features,
                )
            ),
        )(),
        update_totals_callback_type(imports, rollout_totals)(),
        checkpoint_callback,
    ]
    if resolved_job is None:
        callbacks.insert(-2, _actor_update_callback_type(imports, actor_update, probe)())
    else:
        callbacks.insert(-2, resolved_job.observation_callback(imports))

    if offload is not None:
        # Outermost, so the model is off the GPU before the TRL constructor builds the colocated engine.
        trainer_type = parameter_offload_trainer_type(trainer_type, offload)
    failure: BaseException | None = None
    try:
        with context.phase("runtime_initialization", {"backend": "trl"}):
            trainer = trainer_type(
                model=model,
                reward_funcs=_reward_functions(request),
                rollout_func=(
                    None
                    if resolved_job is not None
                    else cast(Any, _rollout_function(context, request, tokenizer, rollout_totals))
                ),
                args=_trainer_arguments(config_type, arguments, request),
                train_dataset=dataset,
                processing_class=tokenizer,
                callbacks=callbacks,
            )
            if resolved_job is not None:
                resolved_job.trainer = trainer
            _configure_liger_loss(trainer, request)
            apply_initial_loss_scale(trainer, precision.initial_loss_scale)
            # Re-check with the engine's resolved limit before the first rollout.
            validate_oversampled_round_capacity(
                request,
                vllm_max_num_seqs=getattr(getattr(trainer, "vllm_generation", None), "max_num_seqs", None),
            )
        resume = str(request.resume_from.path) if request.resume_from is not None else None
        with trainer_lifecycle(trainer):
            try:
                train_output = trainer.train(resume_from_checkpoint=resume)
                if actor_update.active:
                    raise RuntimeError(
                        "TRL training completed before the active actor update reached an optimizer step"
                    )
                if curriculum is not None:
                    state_path = curriculum.save_final_state()
                    context.artifact(
                        ProducedArtifact(
                            name=f"training/{request.policy.id}/{technique}/adaptive-curriculum-state",
                            kind="adaptive-curriculum-state",
                            reference=LocalArtifactRef(
                                curriculum.state_dir.resolve(),
                                _digest_curriculum_state(curriculum.state_dir),
                            ),
                            metadata={
                                "class_field": curriculum.settings.class_field,
                                "decision_count": curriculum.controller.decision_index,
                                "format": "queued-jsonl-with-snapshot",
                                "snapshot": state_path.name,
                            },
                            role="controller-state",
                        )
                    )
                if offload is not None:
                    offload.emit_summary()
                with context.phase("artifact_export", {"backend": "trl"}):
                    return finish_training(
                        context,
                        trainer,
                        train_output,
                        tokenizer,
                        output_dir.parent,
                        technique,
                        request.training.update,
                        imports,
                    )
            except BaseException as error:
                # Keep the rollout evidence of the update that failed.
                rollout_totals.flush()
                actor_update.fail(error)
                retain_checkpoint_after_interruption(
                    context,
                    trainer,
                    error,
                    boundary=update_boundary,
                    publisher=checkpoint_publisher,
                    imports=imports,
                    controller_state_writer=curriculum.checkpoint if curriculum is not None else None,
                )
                raise
    except BaseException as error:
        failure = error
        raise
    finally:
        if curriculum is not None:
            try:
                curriculum.close()
            except BaseException as close_error:
                if failure is None:
                    raise
                failure.add_note(f"failed to close adaptive curriculum state: {close_error!r}")


def _observation_features(
    request: GRPORequest | SAMPORequest | GDPORequest | CAPORequest,
) -> GRPOObservationFeatures:
    """The metrics a run must emit, from its settings and inference engine.

    Structured techniques (SAMPO, GDPO, CAPO) run in a tool environment and
    keep the synchronous-rollout obligations; speculative decoding and a
    quantized KV cache are properties of the engine for every technique.
    """

    if isinstance(request, GRPORequest):
        return GRPOObservationFeatures.from_request(request)
    return replace(
        GRPOObservationFeatures.from_request(request, tool_environment=True),
        asynchronous_rollout=False,
    )


RESOLVED_REPLACED_ARGUMENTS = (
    # Resolved collection runs TRL post11's active rounds itself over explicit
    # reserved rows (collect_active_resolved_population); the dataloader-driven
    # native refill must not also filter the single resolved-update slot.
    "active_sampling",
    "active_sampling_max_batches",
    "active_sampling_reward_std_epsilon",
    "active_sampling_oversample",
    "active_sampling_oversample_refill",
    # Resolved credit is prepared before the update and evaluated by the
    # resolved loss; TRL's rollout_func advantage transport is not used.
    "use_precomputed_advantages",
)


def resolved_native_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """Drop legacy collection/credit transport that the resolved trainer replaces."""
    return {name: value for name, value in arguments.items() if name not in RESOLVED_REPLACED_ARGUMENTS}


def _trainer_arguments(
    config_type: Any,
    arguments: dict[str, Any],
    request: GRPORequest | SAMPORequest | GDPORequest | CAPORequest,
) -> Any:
    """Build the TRL config; the OLMo 3 recipe takes its selectable KL penalty after construction."""

    unsupported = sorted(
        name
        for name in ("active_sampling_oversample", "active_sampling_oversample_refill", "peft_reference")
        if name in arguments and name not in {item.name for item in fields(config_type)}
    )
    if unsupported:
        raise RuntimeError(
            f"{request.training.backend} does not provide {', '.join(unsupported)}; active_sampling oversample, "
            "oversample_refill and kl_reference: base for a continued adapter require TRL 1.12.0.post11 or later"
        )
    config = config_type(**arguments)
    if isinstance(request, GRPORequest) and request.settings.algorithm == "olmo3":
        # Olmo3GRPOConfig declares beta as a fixed init=False field (always 0.0), so
        # the settings' KL penalty is applied here, before the trainer reads it.
        config.beta = request.settings.beta
    return config


def _digest_curriculum_state(path: Path) -> str:
    return digest_curriculum_state(path)


__all__ = ["run_grpo", "run_sampo"]
