"""TRL adapter for Verifiers-driven on-policy distillation.

The student matches the teacher's full next-token distribution (reverse KL) on every token it sampled, through TRL's
``DistillationTrainer``. The teacher scores in the training process, so only a transformers teacher-score binding
works.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from posttrain.common import HubModelRef, JsonValue, LocalArtifactRef, RunContext, TraceObservation

from ...distillation import DistillationBatch, DistillationBatchLedger
from ...online_rl import EnvironmentRollout, RolloutBatch, policy_sampling_from_binding
from ...requests import OnPolicyDistillationRequest
from ...reward_evidence import AssignedCreditEvidence
from .common import (
    BackendTrainingResult,
    callback_type,
    checkpoint_callback_type,
    emit_parameter_counts,
    emit_runtime_versions,
    finish_training,
    framework_imports,
    load_peft_adapter,
    load_pretrained_base,
    load_tokenizer,
    load_trainable_model,
    preserve_recovery_checkpoint_after_error,
    trainer_arguments,
    trainer_lifecycle,
    vllm_rollout_options,
)
from .distribution_distillation import distribution_distillation_trainer_type
from .precision_runtime import require_default_precision


def run_distillation(
    context: RunContext,
    request: OnPolicyDistillationRequest,
    output_dir: Path,
) -> BackendTrainingResult:
    require_default_precision(request.training.backend_options, "on-policy distillation")
    if request.rollout_inference.backend.split("@", 1)[0] != "vllm":
        raise ValueError("the first TRL distillation adapter requires a vLLM student rollout binding")
    if request.teacher_inference.backend.split("@", 1)[0] != "transformers":
        raise ValueError(
            "TRL distillation requires a transformers teacher-score binding: the loss matches the teacher's full "
            "next-token distribution, so the teacher scores in the training process"
        )
    _teacher_hub_ref(request)
    _refuse_removed_options(request.training.backend_options)
    model_dtype = request.training.backend_options.get("model_dtype", "bfloat16")
    if not isinstance(model_dtype, str):
        raise ValueError("TRL distillation model_dtype must be a string")

    try:
        from trl.generation.carbonteq_vllm import (  # pyright: ignore[reportMissingImports]
            CarbonTeqVLLMGeneration,
        )
        from trl.trainer.distillation_config import DistillationConfig  # pyright: ignore[reportMissingImports]
        from trl.trainer.distillation_trainer import DistillationTrainer  # pyright: ignore[reportMissingImports]
    except ImportError as error:
        raise RuntimeError("install posttrain-train with the trl-vllm extra") from error

    imports = framework_imports()
    emit_runtime_versions(context, imports)
    with context.phase("model_loading", {"backend": "trl"}):
        tokenizer = load_tokenizer(request.student, imports)
        model = load_trainable_model(
            request.student,
            request.training.update,
            request.settings.loop,
            imports,
            model_dtype=model_dtype,
        )
    rows = [
        {
            "prompt": [{"role": "user", "content": example.prompt}],
            "example_id": example.id,
            **dict(example.metadata),
        }
        for example in request.bridge.dataset.examples
    ]
    dataset = imports["Dataset"].from_list(rows)
    emit_parameter_counts(context, model, request.training.update)
    policy_revision = request.student.digest or request.student.revision
    if policy_revision is None:
        raise AssertionError("validated student variants require an immutable revision")
    ledger = DistillationBatchLedger(policy_revision)
    arguments, engine_arguments = _distillation_arguments(request, output_dir)
    trainer_type: Any = distribution_distillation_trainer_type(
        DistillationTrainer,
        CarbonTeqVLLMGeneration,
        engine_arguments,
        _rollout_function(context, request, tokenizer, ledger),
        num_generations=request.settings.num_generations,
    )

    class ObservedDistillationTrainer(trainer_type):
        def _get_last_hidden_state(self, unwrapped_model: Any, *args: Any, **kwargs: Any) -> Any:
            """The teacher's forward pass is its whole scoring: the loss projects its hidden states in chunks."""

            teachers = tuple(self.accelerator.unwrap_model(teacher) for teacher in self.teacher_models.values())
            if not any(unwrapped_model is teacher for teacher in teachers):
                return super()._get_last_hidden_state(unwrapped_model, *args, **kwargs)
            started_at = time.perf_counter()
            with context.phase("teacher_scoring", {"backend": "trl"}):
                try:
                    result = super()._get_last_hidden_state(unwrapped_model, *args, **kwargs)
                except Exception:
                    context.metric("train/distill/teacher_failures", 1)
                    raise
                else:
                    context.metric("train/distill/teacher_failures", 0)
                    return result
                finally:
                    context.metric(
                        "train/distill/teacher_latency_ms",
                        (time.perf_counter() - started_at) * 1_000,
                    )

        def training_step(self, *args: Any, **kwargs: Any) -> Any:
            loss = super().training_step(*args, **kwargs)
            non_finite_parameters: list[JsonValue] = []
            torch = imports["torch"]
            model = self.model
            if model is None:
                return loss
            for name, parameter in model.named_parameters():
                gradient = parameter.grad
                if gradient is not None and not bool(torch.isfinite(gradient).all().item()):
                    non_finite_parameters.append(name)
                    if len(non_finite_parameters) == 12:
                        break
            if non_finite_parameters:
                attributes: dict[str, JsonValue] = {
                    "global_step": int(self.state.global_step),
                    "parameter_examples": non_finite_parameters,
                    "parameter_examples_truncated": len(non_finite_parameters) == 12,
                }
                context.event(
                    "training_non_finite_gradients",
                    attributes,
                )
            return loss

    checkpoint_callback = checkpoint_callback_type(
        context,
        imports,
        model=request.student,
        technique="distill",
        settings=request.settings,
        update=request.training.update,
        workspace=output_dir.parent,
    )()
    with context.phase("runtime_initialization", {"backend": "trl"}):
        trainer = ObservedDistillationTrainer(
            model=model,
            teacher_model=cast(Any, _colocated_teacher_model(request, imports)),
            args=DistillationConfig(**arguments),
            train_dataset=dataset,
            processing_class=tokenizer,
            callbacks=[callback_type(context, imports)(), checkpoint_callback],
        )
    if not trainer.teacher_models:
        raise RuntimeError("TRL did not initialize the colocated teacher model")
    resume = str(request.resume_from.path) if request.resume_from is not None else None
    with trainer_lifecycle(trainer):
        try:
            with context.phase("actor_update", {"backend": "trl"}):
                train_output = trainer.train(resume_from_checkpoint=resume)
            with context.phase("artifact_export", {"backend": "trl"}):
                return finish_training(
                    context,
                    trainer,
                    train_output,
                    tokenizer,
                    output_dir.parent,
                    "distill",
                    request.training.update,
                    imports,
                )
        except BaseException as error:
            preserve_recovery_checkpoint_after_error(
                context,
                trainer,
                error,
                technique="distill",
                model=request.student,
                settings=request.settings,
                update=request.training.update,
                imports=imports,
            )
            raise


def _teacher_hub_ref(request: OnPolicyDistillationRequest) -> HubModelRef:
    """The Hugging Face model the teacher scores from: itself, or the base of a materialized adapter."""

    artifact = request.teacher.artifact
    if isinstance(artifact, HubModelRef):
        return artifact
    if isinstance(artifact, LocalArtifactRef) and request.teacher.form in {"adapter", "peft-adapter"}:
        return request.teacher.base
    raise ValueError("TRL distillation requires a Hugging Face teacher or a materialized PEFT adapter teacher")


def _colocated_teacher_model(request: OnPolicyDistillationRequest, imports: dict[str, Any]) -> Any:
    """The teacher TRL scores with in-process: a repo id, or its pinned base with the adapter applied."""

    if isinstance(request.teacher.artifact, HubModelRef):
        return request.teacher.artifact.repo_id
    # The same precision a Hub teacher gets from teacher_model_init_kwargs in _distillation_arguments.
    teacher_dtype = request.teacher_inference.engine.get("dtype", "bfloat16")
    if teacher_dtype not in {"bfloat16", "float16", "float32"}:
        raise ValueError("TRL teacher dtype must be 'bfloat16', 'float16' or 'float32'")
    base = load_pretrained_base(request.teacher, imports, dtype=getattr(imports["torch"], teacher_dtype))
    teacher = load_peft_adapter(base, request.teacher, imports, trainable=False)
    teacher.eval()
    return teacher


def _refuse_removed_options(options: Mapping[str, Any]) -> None:
    """Fail on options of the removed IW-OPD trainer instead of silently training with another objective."""

    if options.get("distillation_loss", "full-distribution") != "full-distribution":
        raise ValueError(
            "TRL distillation_loss must be 'full-distribution': the sampled-token (IW-OPD) trainer was removed"
        )
    if "logits_chunk_size" in options:
        raise ValueError("TRL distillation sizes its own loss chunks; unset logits_chunk_size")
    if options.get("use_liger_kernel", False) is not False:
        raise ValueError("TRL distillation computes its own chunked loss; unset use_liger_kernel")


def _rollout_function(
    context: RunContext,
    request: OnPolicyDistillationRequest,
    tokenizer: Any,
    ledger: DistillationBatchLedger,
) -> Any:
    """Translate a fresh Verifiers batch into the TRL exact-token hook."""

    def run_rollouts(
        prompts: list[Any],
        trainer: Any,
        *,
        inputs: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        if inputs is None or len(inputs) != len(prompts):
            raise ValueError("TRL must provide dataset rows aligned with distillation prompts")
        try:
            example_ids = tuple(str(row["example_id"]) for row in inputs)
        except KeyError as error:
            raise ValueError("every distillation dataset row requires an example_id") from error

        from .online_rl import TrlPolicyGenerator

        step = int(trainer.state.global_step)
        generator = TrlPolicyGenerator(
            trainer,
            tokenizer,
            request.student,
            request.settings,
            request.training,
        )
        with context.phase("rollout", {"backend": "trl", "logical_step": step}):
            rollouts = tuple(
                asyncio.run(
                    request.bridge.run(
                        RolloutBatch(example_ids=example_ids, step=step, model_id=request.student.id),
                        generator,
                    )
                )
            )
        if len(rollouts) != len(inputs):
            raise ValueError("environment rollout count does not match the distillation trainer batch")
        bounded = tuple(
            _bounded_opd_rollout(
                rollout,
                completion_limit=request.settings.max_completion_length,
                sequence_limit=request.settings.loop.max_length,
            )
            for rollout in rollouts
        )
        cut = sum(after is not before for before, after in zip(rollouts, bounded, strict=True))
        context.metric("train/distill/rollouts_truncated", cut, step=step)
        rollouts = bounded
        trace_ids = tuple(rollout.trace.external_id for rollout in rollouts)
        digest = hashlib.sha256()
        digest.update(ledger.policy_revision.encode())
        digest.update(str(step).encode())
        for trace_id in trace_ids:
            digest.update(b"\0")
            digest.update(trace_id.encode())
        batch = DistillationBatch(
            batch_id=f"distill-{digest.hexdigest()[:20]}",
            policy_revision=ledger.policy_revision,
            step=step,
            rollouts=rollouts,
        )
        consumed = ledger.consume(batch)
        attributes = {
            "technique": "distill",
            "student_model_variant_id": request.student.id,
            "teacher_model_variant_id": request.teacher.id,
            "training_settings_id": request.settings.id,
            "distillation_batch_id": batch.batch_id,
            "policy_revision": batch.policy_revision,
            "optimizer_step": step,
        }
        mark_live_observed = getattr(request.bridge, "mark_live_observed", None)
        for rollout in consumed:
            trace = rollout.trace
            context.trace(
                TraceObservation(
                    trace_type=trace.trace_type,
                    external_id=trace.external_id,
                    payload=trace.payload,
                    attributes={
                        **trace.attributes,
                        **attributes,
                        "scored_token_count": sum(rollout.env_mask),
                    },
                    facts=trace.facts,
                )
            )
            if callable(mark_live_observed):
                mark_live_observed(trace.external_id)
        scored_tokens = sum(sum(rollout.env_mask) for rollout in consumed)
        context.metric("train/distill/scored_tokens", scored_tokens, step=step, attributes=attributes)
        context.event(
            "distillation_batch_consumed",
            {
                **attributes,
                "step": step,
                "rollouts": len(consumed),
                "scored_tokens": scored_tokens,
            },
        )
        return {
            "prompt_ids": [list(rollout.prompt_ids) for rollout in consumed],
            "prompt_lengths": [len(rollout.prompt_ids) for rollout in consumed],
            "completion_ids": [list(rollout.completion_ids) for rollout in consumed],
            "completion_loss_mask": [list(rollout.env_mask) for rollout in consumed],
            "logprobs": [list(rollout.sampling_logprobs) for rollout in consumed],
            "rollout_ids": list(trace_ids),
        }

    return run_rollouts


def _bounded_opd_rollout(
    rollout: EnvironmentRollout,
    *,
    completion_limit: int,
    sequence_limit: int,
) -> EnvironmentRollout:
    """Bound an external trajectory to the trainer's lengths while keeping its tokens aligned.

    A multi-turn trajectory includes environment tokens (tool output) between sampled turns and can
    outgrow the completion or total sequence budget. Keep the longest prefix that ends on a
    model-sampled token so the scored span never ends inside environment text.
    """

    capacity = min(completion_limit, sequence_limit - len(rollout.prompt_ids))
    if capacity < 1:
        raise ValueError("OPD rollout prompt leaves no completion capacity")
    original_length = len(rollout.completion_ids)
    if original_length <= capacity:
        return rollout

    retained_length = capacity
    while retained_length > 0 and not rollout.env_mask[retained_length - 1]:
        retained_length -= 1
    if retained_length < 1:
        raise ValueError("bounded OPD rollout retains no model-sampled tokens")

    trace = rollout.trace
    retained_mask = rollout.env_mask[:retained_length]
    return replace(
        rollout,
        completion_ids=rollout.completion_ids[:retained_length],
        sampling_logprobs=rollout.sampling_logprobs[:retained_length],
        env_mask=retained_mask,
        is_truncated=True,
        trace=TraceObservation(
            trace_type=trace.trace_type,
            external_id=trace.external_id,
            payload=trace.payload,
            attributes={
                **trace.attributes,
                "is_truncated": True,
                "original_completion_token_count": original_length,
                "completion_token_count": retained_length,
                "selected_token_count": sum(retained_mask),
            },
            facts=trace.facts,
        ),
        turns=tuple(turn for turn in rollout.turns if turn.completion_end <= retained_length),
        reward_evidence=None,
        assigned_credit=AssignedCreditEvidence(),
    )


def _distillation_arguments(
    request: OnPolicyDistillationRequest,
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """``DistillationConfig`` arguments, and the arguments of the rollout engine the trainer builds itself."""

    teacher_artifact = _teacher_hub_ref(request)
    arguments = trainer_arguments(request.settings.loop, output_dir)
    arguments.pop("max_length")  # the rollout bounds each sequence to it (_bounded_opd_rollout)
    rollout = request.rollout_inference.engine
    speculative_config, engine_kwargs = vllm_rollout_options(request.student, rollout)
    use_bf16 = request.training.backend_options.get("bf16", True)
    if not isinstance(use_bf16, bool):
        raise ValueError("TRL distillation bf16 must be a boolean")
    if not use_bf16:
        arguments["bf16"] = False
        arguments["fp16"] = False
    sampling = policy_sampling_from_binding(
        request.rollout_inference,
        request.settings.max_completion_length,
        default_temperature=request.settings.temperature,
    )
    weight_sync_mode = request.training.backend_options.get("rollout_weight_sync_mode")
    arguments.update(
        {
            "remove_unused_columns": False,
            "beta": 1.0,  # reverse KL
            "temperature": sampling.temperature,
            "max_completion_length": request.settings.max_completion_length,
            "top_p": sampling.top_p,
            "top_k": sampling.top_k,
            "min_p": sampling.min_p,
            "repetition_penalty": sampling.repetition_penalty,
            # The policy generator reads the context limit here to refuse a turn that does not fit.
            "vllm_max_model_length": rollout.get("max_model_len"),
        }
    )
    if isinstance(request.teacher.artifact, HubModelRef):  # an adapter teacher is loaded before the trainer
        arguments["teacher_model_revision"] = teacher_artifact.revision
        arguments["teacher_model_init_kwargs"] = {
            "revision": teacher_artifact.revision,
            "dtype": request.teacher_inference.engine.get("dtype", "bfloat16"),
        }
    if sampling.presence_penalty:
        arguments["generation_kwargs"] = {"presence_penalty": sampling.presence_penalty}
    engine = {
        "mode": rollout.get("mode", "colocate"),
        "server_base_url": rollout.get("base_url"),
        "gpu_memory_utilization": rollout.get("gpu_memory_utilization", 0.3),
        "tensor_parallel_size": rollout.get("tensor_parallel_size", 1),
        "max_model_length": rollout.get("max_model_len"),
        "enable_sleep_mode": rollout.get("sleep_during_optimization", False),
        "weight_sync_mode": (
            weight_sync_mode if isinstance(weight_sync_mode, str) else rollout.get("weight_sync_mode", "full")
        ),
        "speculative_config": speculative_config,
        "engine_kwargs": engine_kwargs,
        "weight_name_prefix": rollout.get("weight_name_prefix"),
    }
    return arguments, engine


__all__ = ["run_distillation"]
