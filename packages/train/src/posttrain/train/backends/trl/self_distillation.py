"""TRL adapter for round-based multi-turn self-distillation (``train.self_distill``).

Each round: the current student (a LoRA adapter served by an in-process vLLM ``AsyncLLM``) runs fresh Verifiers
episodes; every turn's exact prompt and completion tokens are recorded; the episodes become exact token chains with
teacher views from the selected provider; the CarbonTeq TRL fork's ``MultiTurnSDPOTrainer`` trains on them with an
EMA (or frozen start) teacher adapter; and the new student adapter is hot-swapped into vLLM for the next round.
vLLM sleeps (level 1) while the trainer holds the GPU.
"""

from __future__ import annotations

import asyncio
import json
import random
import shutil
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from posttrain.common import JsonValue, RunContext, TraceObservation

from ...online_rl import (
    EnvironmentRollout,
    PolicyTurnRequest,
    PolicyTurnResult,
    RolloutBatch,
    policy_sampling_from_binding,
    run_observed_rollouts,
)
from ...requests import SelfDistillationRequest
from ...results import TrainingSummary
from ...self_distillation import (
    ExactTokenChain,
    SelfDistillationEpisode,
    TeacherView,
    TurnRecorder,
    resolve_teacher_context_provider,
    teacher_views,
)
from ..common import BackendTrainingResult
from .common import (
    emit_parameter_counts,
    emit_runtime_versions,
    framework_imports,
    load_tokenizer,
    load_trainable_model,
)
from .parameter_offload import TrainerOffload
from .precision_runtime import require_default_precision
from .self_distillation_checkpoints import CHECKPOINT_PREFIX, latest_complete_checkpoint


class VllmRolloutHost:
    """The student served by the TRL fork's colocated ``LoRARolloutEngine``; exposes the TRL generator surface.

    ``TrlPolicyGenerator`` calls ``_generate_single_turn`` from a worker thread and reads the sampling attributes.
    """

    def __init__(self, request: SelfDistillationRequest, *, engine: Any = None) -> None:
        from trl.generation.lora_hot_swap import LoRARolloutEngine

        from .common import vllm_rollout_options

        settings, inference = request.settings, request.inference
        sampling = policy_sampling_from_binding(
            inference, settings.max_completion_length, default_temperature=settings.temperature
        )
        self.temperature, self.top_p, self.top_k = sampling.temperature, sampling.top_p, sampling.top_k
        self.min_p, self.repetition_penalty = sampling.min_p, sampling.repetition_penalty
        self.args = type(
            "GenerationArgs",
            (),
            {
                "generation_kwargs": {"presence_penalty": sampling.presence_penalty},
                "vllm_max_model_length": inference.engine.get("max_model_len"),
            },
        )
        self.sampling = {
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "top_k": sampling.top_k if sampling.top_k > 0 else -1,
            "min_p": sampling.min_p or 0.0,
            "repetition_penalty": sampling.repetition_penalty,
            "presence_penalty": sampling.presence_penalty,
            "max_tokens": sampling.max_tokens,
            "skip_special_tokens": False,
        }
        speculative, options = vllm_rollout_options(request.policy, inference.engine)
        engine_options = inference.engine
        rank = int(getattr(request.training.update, "rank", 16))
        engine_kwargs: dict[str, Any] = {
            "model": request.policy.base.repo_id,
            "revision": request.policy.base.revision,
            "tokenizer": request.policy.base.repo_id,
            "max_lora_rank": max(8, 1 << (rank - 1).bit_length()),
            "max_loras": 1,
            "gpu_memory_utilization": float(cast(float, engine_options.get("gpu_memory_utilization", 0.5))),
            "max_model_len": int(
                cast(
                    int,
                    engine_options.get("max_model_len", settings.max_prompt_length + settings.max_completion_length),
                )
            ),
            "seed": settings.loop.seed,
            "trust_remote_code": request.policy.provenance.get("trust_remote_code") is True,
            **(options or {}),
        }
        if speculative is not None:
            engine_kwargs["speculative_config"] = speculative
        self.engine = LoRARolloutEngine(engine_kwargs, name_prefix="self-distill", engine=engine)

    def load_student(self, adapter_dir: Path) -> str:
        return self.engine.load_adapter(adapter_dir)

    def suspend(self) -> None:
        self.engine.suspend()

    def close(self) -> None:
        self.engine.close()

    def _generate_single_turn(
        self,
        prompts: list[list[int]],
        images: Any = None,
        kwargs: Any = None,
        num_generations: int = 1,
        *,
        return_generation_logprobs: bool = True,
    ) -> tuple[list[list[int]], list[list[float]] | None]:
        if num_generations != 1:
            raise ValueError("the self-distillation policy generator samples one completion per prompt")
        del images, kwargs
        results = self.engine.generate(prompts, self.sampling)
        return [ids for ids, _ in results], (
            [logprobs for _, logprobs in results] if return_generation_logprobs else None
        )


class RecordingGenerator:
    """A policy generator that records every turn for exact-chain reconstruction."""

    def __init__(self, generator: Any, recorder: TurnRecorder) -> None:
        self._generator, self._recorder = generator, recorder

    async def generate(self, request: PolicyTurnRequest) -> PolicyTurnResult:
        result = await self._generator.generate(request)
        self._recorder.record(request, result)
        return result


def round_examples(request: SelfDistillationRequest, round_number: int) -> RolloutBatch:
    """The round's prompts: a seeded permutation of the environment's tasks, cycled, each ``num_generations`` times."""

    settings = request.settings
    examples = [example.id for example in request.bridge.dataset.examples]
    order = list(examples)
    random.Random(settings.loop.seed).shuffle(order)
    count = settings.num_prompts_per_round
    start = ((round_number - 1) * count) % len(order)
    chosen = [order[(start + i) % len(order)] for i in range(count)]
    example_ids, groups, rollouts = [], [], []
    for group, example in enumerate(chosen):
        for generation in range(settings.num_generations):
            example_ids.append(example)
            groups.append(f"round/{round_number}/group/{group}")
            rollouts.append(f"round/{round_number}/response/{group * settings.num_generations + generation}")
    return RolloutBatch(
        example_ids=tuple(example_ids),
        step=round_number - 1,
        model_id=request.policy.id,
        prompt_group_ids=tuple(groups),
        rollout_ids=tuple(rollouts),
    )


def _with_action_text(tokenizer: Any, chain: ExactTokenChain) -> ExactTokenChain:
    segments = tuple(
        replace(segment, text=tokenizer.decode(list(segment.token_ids), skip_special_tokens=True))
        if segment.kind == "action"
        else segment
        for segment in chain.segments
    )
    return replace(chain, segments=segments)


def _final_text(chain: ExactTokenChain, think_close: str = "</think>") -> str:
    last = next(segment for segment in reversed(chain.segments) if segment.kind == "action")
    return (last.text or "").split(think_close, 1)[-1].strip()


def episodes_from_rollouts(
    rollouts: Sequence[EnvironmentRollout],
    batch: RolloutBatch,
    recorder: TurnRecorder,
    tokenizer: Any,
) -> tuple[list[SelfDistillationEpisode], list[dict[str, JsonValue]]]:
    """Exact chains for the admitted rollouts, and an exclusion record for the others."""

    groups = dict(zip(batch.rollout_ids, batch.prompt_group_ids, strict=True)) if batch.rollout_ids else {}
    episodes, excluded = [], []
    for index, rollout in enumerate(rollouts):
        trace_id = rollout.trace.external_id
        chain = recorder.chain_for(rollout)
        if isinstance(chain, str):
            excluded.append({"episode_id": trace_id, "reason": chain})
            continue
        chain = _with_action_text(tokenizer, chain)
        group = groups.get(batch.rollout_ids[index]) if index < len(batch.rollout_ids) else None
        episodes.append(
            SelfDistillationEpisode(
                episode_id=trace_id,
                example_id=rollout.example_id,
                prompt_group_id=group or rollout.example_id,
                reward=float(rollout.reward),
                is_truncated=rollout.is_truncated,
                chain=chain,
                final_text=_final_text(chain),
                native_trace=rollout.trace,
            )
        )
    return episodes, excluded


def trl_training_episodes(
    views: Sequence[tuple[SelfDistillationEpisode, TeacherView | None]],
    thinking: str,
) -> tuple[list[tuple[Any, Any]], list[dict[str, JsonValue]]]:
    """Translate episodes and teacher views into the TRL fork's ``TokenChain``/``TeacherContext``."""

    from trl.experimental.sdpo import TeacherContext, TokenChain

    selected, excluded = [], []
    for episode, view in views:
        if view is None:
            excluded.append({"episode_id": episode.episode_id, "reason": "no_teacher_context"})
            continue
        selected.append(
            (
                TokenChain.from_dict(episode.chain.as_dict(episode.episode_id)),
                TeacherContext(
                    first_message=view.first_message,
                    notes=dict(view.notes),
                    note_role=view.note_role,
                    user_notes=dict(view.user_notes),
                    thinking=cast(Any, thinking),
                    last_turn=view.last_turn,
                    extra_turns=tuple(view.extra_turns),
                    stop_decision_turn=view.stop_decision_turn,
                    weight=view.weight,
                ),
            )
        )
    return selected, excluded


def sdpo_config(request: SelfDistillationRequest) -> Any:
    from trl.experimental.sdpo import MultiTurnSDPOConfig

    settings, loop = request.settings, request.settings.loop
    thinking = request.training.renderer.reasoning_mode
    return MultiTurnSDPOConfig(
        learning_rate=loop.learning_rate,
        episodes_per_step=settings.episodes_per_step,
        max_grad_norm=loop.max_grad_norm,
        teacher_update_rate=settings.teacher_update_rate if settings.teacher == "ema" else 0.0,
        shuffle_seed_base=loop.seed,
        distillation_topk=settings.distillation_topk,
        distillation_alpha=settings.distillation_alpha,
        importance_ratio_cap=settings.importance_ratio_cap,
        loss_chunk_size=settings.loss_chunk_size,
        loss_tokens=settings.loss_tokens,
        untrained_call_parameters=settings.untrained_call_parameters,
        enable_thinking=(thinking == "thinking") if request.policy.family == "qwen3.5" else None,
        trainer_reserved_limit_gib=float(
            cast(float, request.training.backend_options.get("trainer_reserved_limit_gib", 4.0))
        ),
    )


def _prune_checkpoints(output_dir: Path, keep: int) -> None:
    checkpoints = sorted(
        (p for p in output_dir.glob(f"{CHECKPOINT_PREFIX}*") if p.name.removeprefix(CHECKPOINT_PREFIX).isdigit()),
        key=lambda path: int(path.name.removeprefix(CHECKPOINT_PREFIX)),
    )
    for path in checkpoints[:-keep]:
        shutil.rmtree(path)


def _observe_rollouts(
    context: RunContext,
    request: SelfDistillationRequest,
    rollouts: Sequence[EnvironmentRollout],
    attributes: dict[str, JsonValue],
    admitted: set[str],
) -> None:
    mark_live_observed = getattr(request.bridge, "mark_live_observed", None)
    for rollout in rollouts:
        trace = rollout.trace
        context.trace(
            TraceObservation(
                trace_type=trace.trace_type,
                external_id=trace.external_id,
                payload=trace.payload,
                attributes={
                    **trace.attributes,
                    **attributes,
                    "self_distill_admitted": trace.external_id in admitted,
                    "sampled_token_count": sum(rollout.env_mask),
                },
                facts=trace.facts,
            )
        )
        if callable(mark_live_observed):
            mark_live_observed(trace.external_id)


def run_self_distillation(
    context: RunContext,
    request: SelfDistillationRequest,
    output_dir: Path,
) -> BackendTrainingResult:
    require_default_precision(request.training.backend_options, "self-distillation")
    if request.inference.backend.split("@", 1)[0] != "vllm":
        raise ValueError("TRL self-distillation requires a vLLM rollout binding")
    if request.inference.engine.get("mode", "colocate") != "colocate":
        raise ValueError("TRL self-distillation runs vLLM colocated with the trainer")
    model_dtype = request.training.backend_options.get("model_dtype", "bfloat16")
    if not isinstance(model_dtype, str):
        raise ValueError("TRL self-distillation model_dtype must be a string")
    try:
        from trl.experimental.sdpo import MultiTurnSDPOTrainer
    except ImportError as error:
        raise RuntimeError("the pinned TRL fork lacks trl.experimental.sdpo.MultiTurnSDPOTrainer") from error

    settings = request.settings
    provider = resolve_teacher_context_provider(settings.teacher_context)
    imports = framework_imports()
    emit_runtime_versions(context, imports)
    output_dir.mkdir(parents=True, exist_ok=True)
    workspace = output_dir.parent
    with context.phase("model_loading", {"backend": "trl"}):
        tokenizer = load_tokenizer(request.policy, imports)
        model = load_trainable_model(
            request.policy, request.training.update, settings.loop, imports, model_dtype=model_dtype
        )
        if settings.loop.gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
    emit_parameter_counts(context, model, request.training.update)
    config = sdpo_config(request)
    resume = request.resume_from.path if request.resume_from is not None else None
    if resume is not None:
        trainer = MultiTurnSDPOTrainer.from_checkpoint(resume, model, tokenizer, config)
        history = json.loads((resume / "history.json").read_text()) if (resume / "history.json").exists() else []
    else:
        trainer = MultiTurnSDPOTrainer(model, tokenizer, config)
        history = []
    first_round = trainer.round_index + 1
    recorder = TurnRecorder()
    started = time.monotonic()
    torch = imports["torch"]
    runtime = request.training.runtime
    offload = None
    if runtime.parameter_offload or runtime.optimizer_offload:
        offload = TrainerOffload(
            torch, parameters=runtime.parameter_offload, optimizer_state=runtime.optimizer_offload, context=context
        )
        offload.track(lambda: (model,), lambda: trainer.optimizer)
        # vLLM requires its gpu_memory_utilization share free at start; the engine starts resident and the trainer
        # returns when the round's rollouts end and the engine sleeps.
        offload.offload()
    with context.phase("runtime_initialization", {"backend": "trl"}):
        host = VllmRolloutHost(request)
    if offload is not None:
        offload.bind_engine(host.engine.engine)
    from .online_rl import TrlPolicyGenerator

    generator = RecordingGenerator(
        TrlPolicyGenerator(
            host,
            tokenizer,
            request.policy,
            cast(Any, settings),
            request.training,
            retain_generation_logprobs=True,
        ),
        recorder,
    )
    policy_dir = workspace / "rollout-policy"
    try:
        host.load_student(trainer.save_student(policy_dir / f"v{trainer.round_index}"))
        for round_number in range(first_round, settings.rounds + 1):
            attributes: dict[str, JsonValue] = {
                "technique": "self_distill",
                "training_settings_id": settings.id,
                "round": round_number,
                "policy_version": host.engine.version,
                "teacher": settings.teacher,
                "teacher_context": settings.teacher_context,
            }
            batch = round_examples(request, round_number)
            recorder.clear()
            with context.phase("rollout", {"backend": "trl", "logical_step": round_number}):
                rollouts = tuple(
                    asyncio.run(run_observed_rollouts(request.bridge, batch, generator, lambda _trace: None))
                )
            host.suspend()
            episodes, excluded = episodes_from_rollouts(rollouts, batch, recorder, tokenizer)
            views = teacher_views(episodes, provider, settings)
            selected, no_view = trl_training_episodes(views, settings.teacher_thinking)
            with context.phase("actor_update", {"backend": "trl", "logical_step": round_number}):
                result = trainer.train_round(selected, seed=round_number)
            summary = result.summary()
            admitted = {str(a["episode_id"]) for a in result.admission if a["admitted"]}
            _observe_rollouts(context, request, rollouts, attributes, admitted)
            rewards = [float(r.reward) for r in rollouts]
            exclusions = Counter(
                [str(e["reason"]) for e in (*excluded, *no_view)]
                + [str(a["reason"]) for a in result.admission if not a["admitted"]]
            )
            row = {
                **summary,
                "rollouts": len(rollouts),
                "reward_mean": sum(rewards) / len(rewards) if rewards else 0.0,
                "success_rate": (
                    sum(r >= settings.success_threshold for r in rewards) / len(rewards) if rewards else 0.0
                ),
                "excluded": dict(exclusions),
            }
            history.append(row)
            metrics = {
                "train/self_distill/rollouts": float(len(rollouts)),
                "train/self_distill/admitted": float(summary["admitted"]),
                "train/self_distill/trained_tokens": float(summary["trained_tokens"]),
                "train/self_distill/reward_mean": float(row["reward_mean"]),
                "train/self_distill/success_rate": float(row["success_rate"]),
                "train/self_distill/optimizer_steps": float(summary["steps"]),
                "train/self_distill/oom_episodes": float(summary["oom"]),
            }
            if summary["last_loss"] is not None:
                metrics["train/self_distill/loss"] = float(summary["last_loss"])
            if summary["mean_ratio"] is not None:
                metrics["train/self_distill/importance_ratio"] = float(summary["mean_ratio"])
            context.metrics(metrics, step=round_number, attributes=attributes)
            context.event("self_distillation_round_completed", {**attributes, **_json_row(row)})
            checkpoint = trainer.save_checkpoint(output_dir / f"{CHECKPOINT_PREFIX}{round_number}")
            (checkpoint / "history.json").write_text(json.dumps(history, indent=1))
            _prune_checkpoints(output_dir, max(1, settings.loop.checkpoint_limit))
            trainer.release_training_memory()
            if round_number < settings.rounds:
                host.load_student(trainer.save_student(policy_dir / f"v{round_number}"))
    finally:
        host.close()
    offload_summary = offload.emit_summary() if offload is not None else None
    if trainer.global_step < 1:
        raise RuntimeError("self-distillation finished without an optimizer step; no episode was admitted")
    with context.phase("artifact_export", {"backend": "trl"}):
        model_dir = workspace / "adapter"
        trainer.save_student(model_dir)
        tokenizer.save_pretrained(model_dir)
    runtime = time.monotonic() - started
    losses = [row["last_loss"] for row in history if row.get("last_loss") is not None]
    episodes_trained = sum(int(row.get("admitted", 0)) for row in history)
    summary = TrainingSummary(
        global_step=trainer.global_step,
        train_loss=float(losses[-1]) if losses else 0.0,
        runtime_seconds=runtime,
        samples_per_second=episodes_trained / runtime if runtime > 0 else 0.0,
        steps_per_second=trainer.global_step / runtime if runtime > 0 else 0.0,
    )
    summary_file = workspace / "training-summary.json"
    summary_file.write_text(
        json.dumps(
            {
                "technique": "self_distill",
                "summary": {
                    "global_step": summary.global_step,
                    "train_loss": summary.train_loss,
                    "runtime_seconds": summary.runtime_seconds,
                    "samples_per_second": summary.samples_per_second,
                    "steps_per_second": summary.steps_per_second,
                },
                "rounds": history,
                "trainer_config": config.to_dict(),
                "rollout_engine": {k: v for k, v in host.engine.engine_kwargs.items() if k != "speculative_config"},
                "policy_versions": host.engine.history,
                "trainer_offload": offload_summary,
            },
            indent=2,
            sort_keys=True,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    if torch.cuda.is_available():
        context.metrics({"train/peak_gpu_memory_gib": torch.cuda.max_memory_allocated() / (1024**3)})
    return BackendTrainingResult(summary, model_dir, latest_complete_checkpoint(output_dir), summary_file)


def _json_row(row: dict[str, Any]) -> dict[str, JsonValue]:
    return cast(dict[str, JsonValue], json.loads(json.dumps(row, default=str)))


__all__ = [
    "RecordingGenerator",
    "VllmRolloutHost",
    "episodes_from_rollouts",
    "latest_complete_checkpoint",
    "round_examples",
    "run_self_distillation",
    "sdpo_config",
    "trl_training_episodes",
]
