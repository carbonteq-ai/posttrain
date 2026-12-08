"""Compose the pinned Verifiers v1 environment, client, runner, and trace schema."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

from posttrain.common import JsonValue, RunContext, TraceObservation
from posttrain.environment import (
    final_call_overflowed_context,
    project_verifiers_trace_facts,
    verifiers_trace_attributes,
)
from posttrain.environment.verifiers_runtime import (
    materialize_verifiers_environment,
    verifiers_environment_types,
)

from ...requests import EvaluateRequest, RemotePolicy
from ...results import EvaluationPopulation
from .synchronization import TraceSyncStats, VerifiersTraceSynchronizer

type EvaluationContext = RunContext


@dataclass(frozen=True, slots=True)
class VerifiersRunResult:
    trace_ids: tuple[str, ...]
    synchronization: TraceSyncStats
    population: EvaluationPopulation


class _NativeEnvConfig(Protocol):
    max_total_tokens: int | None

    def model_dump(self, *, mode: str) -> dict[str, Any]: ...


def _imports() -> tuple[type[Any], Callable[[object], Any], tuple[type[Any], Any]]:
    try:
        from .runtime import configure_preinstalled_runtime

        configure_preinstalled_runtime()
        from verifiers.v1.cli.eval.runner import run_eval  # pyright: ignore[reportMissingImports]

        try:
            from verifiers.v1.configs.eval import EvalConfig  # pyright: ignore[reportMissingImports]
        except ImportError:
            from verifiers.v1.configs.cli.eval import EvalConfig
        EnvConfig, _ = verifiers_environment_types()
    except ImportError as error:
        raise RuntimeError("install posttrain-eval with the verifiers extra") from error
    return EvalConfig, materialize_verifiers_environment, (EnvConfig, run_eval)


def _native_sampling(request: EvaluateRequest) -> dict[str, JsonValue]:
    policy = request.environment.sampling
    values: dict[str, JsonValue] = {
        "temperature": policy.temperature,
        "max_tokens": policy.max_tokens,
    }
    if policy.top_p is not None:
        values["top_p"] = policy.top_p
    values["top_k"] = policy.top_k
    if policy.min_p is not None:
        values["min_p"] = policy.min_p
    values["repetition_penalty"] = policy.repetition_penalty
    values["presence_penalty"] = policy.presence_penalty
    if policy.reasoning_effort is not None:
        values["reasoning_effort"] = policy.reasoning_effort
    if not isinstance(request.model, RemotePolicy):
        template_kwargs = request.model.conversation.reasoning_mode(request.resolved_reasoning_mode).kwargs()
        if template_kwargs:
            values["chat_template_kwargs"] = cast(dict[str, JsonValue], template_kwargs)
    service = request.remote_service
    if service is not None:
        values.update(service.request_defaults)
    return values


def _build_native(request: EvaluateRequest, output_dir: Path) -> tuple[Any, Any, Any]:
    EvalConfig, Environment, (EnvConfig, run_eval) = _imports()
    base = request.environment.activate()
    if not isinstance(base, EnvConfig):
        raise TypeError("environment factories must return verifiers.v1.EnvConfig")
    base = cast(_NativeEnvConfig, base)
    num_tasks, num_rollouts, max_concurrent = request.resolved_budget
    endpoint = request.resolved_endpoint
    service = request.remote_service
    client: dict[str, JsonValue] = {
        "type": "eval",
        "base_url": endpoint.base_url,
        "api_key_var": endpoint.api_key_var,
    }
    if service is not None and service.headers:
        client["headers"] = dict(service.headers)
    raw = base.model_dump(mode="python")
    if "env" in EvalConfig.model_fields:
        agent = raw.get("agent")
        if not isinstance(agent, dict):
            raise ValueError("evaluation context limits currently require a single-agent environment")
        agent["max_total_tokens"] = min(request.context_window, agent.get("max_total_tokens") or request.context_window)
        config_values: dict[str, Any] = {
            "env": raw,
            "model": endpoint.served_model,
            "client": client,
            "sampling": _native_sampling(request),
            "num_tasks": num_tasks,
            "num_rollouts": num_rollouts,
            "max_concurrent": max_concurrent,
            "shuffle": request.resolved_shuffle,
            "output_dir": output_dir,
            "run": {"name": "posttrain", "dir": "."},
            "push": False,
            "rich": None,
            "serve": None,
        }
        if request.manifest is not None:
            config_values["task_keys"] = [item.task.key for item in request.manifest.tasks]
        config = EvalConfig.model_validate(config_values)
        return Environment(config.env), config, run_eval
    raw.update(
        {
            "model": endpoint.served_model,
            "client": client,
            "sampling": _native_sampling(request),
            "num_tasks": num_tasks,
            "num_rollouts": num_rollouts,
            "max_concurrent": max_concurrent,
            "shuffle": request.resolved_shuffle,
            "max_total_tokens": min(
                request.context_window,
                base.max_total_tokens or request.context_window,
            ),
            "output_dir": output_dir,
            "push": False,
            "rich": False,
            "server": False,
        }
    )
    if request.manifest is not None:
        raw["task_keys"] = [item.task.key for item in request.manifest.tasks]
    config = EvalConfig.model_validate(raw)
    return Environment(config), config, run_eval


def _emit_batch(context: EvaluationContext, request: EvaluateRequest, records: list[dict[str, Any]]) -> None:
    num_tasks, num_rollouts, _ = request.resolved_budget
    measurement = request.plan.measurement_for(request.environment_id)
    attributes = {
        "evaluation_subject_id": request.model.id,
        "evaluation_plan_id": request.plan.id,
        "evaluation_plan_kind": request.plan.kind,
        "environment_id": request.environment.id,
        "environment_category": request.environment.category,
        "inference_binding_id": request.inference.id,
        "execution_target_id": request.target.id,
        "num_tasks": num_tasks,
        "num_rollouts": num_rollouts,
        "evaluation_estimator": measurement.estimator,
        "evaluation_missing_policy": measurement.missing,
        "task_selection": "verifiers-fixed-shuffle" if request.resolved_shuffle else "head",
    }
    if request.manifest is not None:
        attributes.update(
            {
                "task_selection": "resolved-manifest",
                "evaluation_manifest_digest": request.manifest.digest,
                "evaluation_inventory_digest": request.manifest.inventory_digest,
                "evaluation_selected_tasks": len(request.manifest.tasks),
            }
        )
    selected_tasks = {item.task.key: item for item in request.manifest.tasks} if request.manifest is not None else {}
    if isinstance(request.model, RemotePolicy):
        assert request.remote_service is not None
        attributes.update(
            {
                "evaluation_subject_kind": "remote-policy",
                "remote_policy_revision": request.model.revision,
                "remote_service_id": request.remote_service.id,
                "remote_service_revision": request.remote_service.revision,
                "remote_service_protocol": request.remote_service.protocol,
                "remote_service_origin": request.remote_service.origin,
            }
        )
    else:
        attributes.update(
            {
                "evaluation_subject_kind": "model-variant",
                "model_variant_id": request.model.id,
                **request.model.trace_identity(),
            }
        )
    reward_component_sources = request.plan.environment(request.environment_id).reward_component_sources
    expanded: list[tuple[dict[str, Any], dict[str, JsonValue]]] = []
    for record in records:
        if "traces" in record:
            run = record.get("run")
            repetition_index = run.get("repetition_index") if isinstance(run, dict) else None
            task = record.get("task")
            task_key = task.get("key") if isinstance(task, dict) else None
            selected = selected_tasks.get(task_key) if isinstance(task_key, str) else None
            selection_attributes: dict[str, JsonValue] = {}
            if selected is not None:
                selection_attributes = {
                    "evaluation_task_target_weight": selected.target_weight,
                    "evaluation_task_inclusion_probability": selected.inclusion_probability,
                    "evaluation_task_stratum": selected.stratum,
                    "evaluation_task_facets": [
                        {"dimension": facet.dimension, "value": facet.value} for facet in selected.task.facets
                    ],
                }
            for trace in record["traces"]:
                expanded.append(
                    (
                        trace,
                        {
                            "episode_id": record["id"],
                            "episode_ok": record["ok"],
                            **(
                                {"evaluation_repetition_index": repetition_index}
                                if isinstance(repetition_index, int) and repetition_index >= 0
                                else {}
                            ),
                            "evaluation_execution_attempt_index": 0,
                            **selection_attributes,
                            "projection": "verifiers-episode-traces@1",
                        },
                    )
                )
        else:
            expanded.append((record, {}))
    for record, episode_attributes in expanded:
        observed = _observed_model(record)
        trace_attributes = {**attributes, **verifiers_trace_attributes(record), **episode_attributes}
        if observed is not None:
            trace_attributes["observed_model"] = observed
        facts = project_verifiers_trace_facts(
            record,
            attributes=trace_attributes,
            reward_component_sources=reward_component_sources,
        )
        context.trace(
            TraceObservation(
                trace_type="verifiers",
                external_id=str(record["id"]),
                payload=record,
                attributes=trace_attributes,
                facts=(facts,),
            )
        )


def _observed_model(record: dict[str, Any]) -> str | None:
    agent = record.get("agent")
    model = agent.get("model") if isinstance(agent, dict) else None
    return str(model) if isinstance(model, str) and model else None


def _field(value: object, name: str) -> object:
    return value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)


def _model_call_error_flags(episode: object, *, modern: bool) -> tuple[bool, bool, bool]:
    """Inspect provider failures without trusting episode-level `ok` alone.

    The flags are diagnostics. A final context-overflow refusal makes the attempt
    truncated; any other model-call error invalidates it, even if unrecognized.
    """

    traces = _field(episode, "traces") if modern else (episode,)
    if not isinstance(traces, (list, tuple)):
        return False, False, False
    found = http_400 = context_overflow = False
    for trace in traces:
        calls = _field(trace, "calls")
        if not isinstance(calls, (list, tuple)):
            continue
        for call in calls:
            error = _field(call, "error")
            if error in (None, False, ""):
                continue
            found = True
            status = _field(error, "status_code")
            if status == 400:
                http_400 = True
                message = _field(error, "message")
                if isinstance(message, str) and "maximum context length" in message.lower():
                    context_overflow = True
    return found, http_400, context_overflow


def _ended_by_context_overflow(episode: object, *, modern: bool) -> bool:
    """Whether the episode's last model request was refused for exceeding the context."""

    traces = _field(episode, "traces") if modern else (episode,)
    if not isinstance(traces, (list, tuple)) or not traces:
        return False
    return final_call_overflowed_context(_field(traces[-1], "calls"))


def _has_other_call_error(episode: object, *, modern: bool, overflowed: bool) -> bool:
    """Whether a model call failed other than a final context-overflow refusal."""

    traces = _field(episode, "traces") if modern else (episode,)
    if not isinstance(traces, (list, tuple)):
        return False
    errors = [
        call
        for trace in traces
        if isinstance(calls := _field(trace, "calls"), (list, tuple))
        for call in calls
        if _field(call, "error") not in (None, False, "")
    ]
    return len(errors) > (1 if overflowed else 0)


def _evaluation_population(traces: list[Any], *, modern: bool, expected: int) -> EvaluationPopulation:
    call_errors = [_model_call_error_flags(episode, modern=modern) for episode in traces]
    # An episode that ran out of context is truncated and keeps the reward the
    # environment scored; only other errors make the attempt fail.
    overflowed = [_ended_by_context_overflow(episode, modern=modern) for episode in traces]
    execution_failed = [
        (not episode.ok if modern else bool(episode.has_error))
        or _has_other_call_error(episode, modern=modern, overflowed=overflowed[index])
        for index, episode in enumerate(traces)
    ]
    return EvaluationPopulation(
        attempted=len(traces),
        complete=sum(
            not execution_failed[index] and (bool(episode.ok) if modern else bool(episode.is_completed))
            for index, episode in enumerate(traces)
        ),
        failed=sum(execution_failed),
        truncated=sum(
            not execution_failed[index]
            and (
                overflowed[index]
                or (any(child.is_truncated for child in episode.traces) if modern else bool(episode.is_truncated))
            )
            for index, episode in enumerate(traces)
        ),
        coverage_missing=max(expected - len(traces), 0),
        model_call_error_rollouts=sum(flags[0] for flags in call_errors),
        model_call_http_400_rollouts=sum(flags[1] for flags in call_errors),
        context_overflow_rollouts=sum(flags[2] for flags in call_errors),
    )


async def _run(context: EvaluationContext, request: EvaluateRequest, output_dir: Path) -> VerifiersRunResult:
    environment, config, native_run = _build_native(request, output_dir)
    trace_path = output_dir / "traces.jsonl"
    sync = VerifiersTraceSynchronizer(
        trace_path,
        lambda records: _emit_batch(context, request, records),
    )
    modern = hasattr(config, "env")
    task = asyncio.create_task(native_run(config) if modern else native_run(environment, config))
    try:
        while not task.done():
            context.cancellation.raise_if_cancelled()
            # Parsing and validating an episode can take seconds (multi-turn tool-use episodes
            # reach hundreds of MB); off the event loop, rollouts keep running meanwhile.
            # Only this coroutine touches the synchronizer, one drain at a time.
            await asyncio.to_thread(sync.drain)
            await asyncio.sleep(0.1)
        traces = await task
    except BaseException:
        task.cancel()
        try:
            await task
        except BaseException:
            pass
        raise
    finally:
        stats = sync.finalize()
    expected = request.resolved_budget[0] * request.resolved_budget[1]
    population = _evaluation_population(traces, modern=modern, expected=expected)
    return VerifiersRunResult(
        tuple(child.id for episode in traces for child in episode.traces)
        if modern
        else tuple(trace.id for trace in traces),
        stats,
        population,
    )


def run_verifiers(
    context: EvaluationContext,
    request: EvaluateRequest,
    output_dir: Path,
) -> VerifiersRunResult:
    """Run one native Verifiers environment and stream completed trace records."""

    with context.phase("evaluation", {"backend": "verifiers"}):
        return asyncio.run(_run(context, request, output_dir))


__all__ = ["VerifiersRunResult", "run_verifiers"]
