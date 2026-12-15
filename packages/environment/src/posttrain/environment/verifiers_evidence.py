"""Versioned scalar evidence projected from native Verifiers trace records."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import cast

from posttrain.common import (
    EPISODE_ENDING_ATTRIBUTE,
    EpisodeEnding,
    JsonValue,
    SignalSource,
    TraceFactSet,
    TraceRewardComponent,
    episode_ending_is_truncated,
)

# v5: facts record the task id and prompt-group id, so group rewards aggregate
# from indexed facts. v6: thinking tokens come only from per-call usage, which
# the renderer fills on the train path (carbonteq-renderers); model-specific
# recovery rules are gone. v7: an episode whose final model request was
# rejected for exceeding the context is truncated, not an error, and keeps the
# reward the environment scored. v9: the episode ending label is a fact
# dimension (`episode_ending`), which needs Trackio 0.31.5.post14.dev32.
# v10: a call whose reasoning count the renderer recovered from the stored reply
# text (traces without sampled token ids, such as chat-completion evaluations)
# marks its usage `reasoning_tokens_source: renderer_retokenized_text`, and the
# thinking fact records that provenance instead of provider usage. v11: the
# environment's own numeric per-episode metrics (the native record's `metrics`)
# become `environment_metrics`, recorded once per trace; the environment names
# them and the framework never interprets them.
VERIFIERS_FACT_CALCULATOR_VERSION = "verifiers-trace-facts.v11"
MAX_ENVIRONMENT_METRICS = 128
"""Most environment metrics kept per trace; the rest are dropped and the provenance says so."""
RENDERER_RETOKENIZED_TEXT = "renderer_retokenized_text"
"""Usage source of a reasoning count the renderer recovered from reply text, not sampled token ids."""

# Verifiers stop conditions that are limits, and the ending each one records.
# `context_length` and `harness_timeout` come from pre-v1 Verifiers records.
_LIMIT_STOP_CONDITIONS: dict[str, EpisodeEnding] = {
    "max_turns": "turn_limit",
    "max_input_tokens": "token_budget",
    "max_output_tokens": "token_budget",
    "max_total_tokens": "token_budget",
    "context_length": "context_rejected",
    "harness_timeout": "time_limit",
}


def verifiers_trace_attributes(record: Mapping[str, object]) -> dict[str, JsonValue]:
    """Return shared source attributes without importing the Verifiers runtime."""

    return {
        "model": _model(record),
        "is_truncated": verifiers_trace_is_truncated(record),
        "has_error": verifiers_trace_has_error(record),
        EPISODE_ENDING_ATTRIBUTE: verifiers_episode_ending(record),
        "trace_schema_version": _nonnegative_int(record.get("version")),
    }


def is_context_overflow_error(error: object) -> bool:
    """Whether a model-call error is the server refusing a request over its context.

    vLLM rejects a request whose prompt plus requested output exceeds the model's
    context with HTTP 400 "This model's maximum context length is N tokens".
    Works on serialized errors and live Verifiers error objects.
    """

    message = error.get("message") if isinstance(error, Mapping) else getattr(error, "message", None)
    return isinstance(message, str) and "maximum context length" in message.lower()


def final_call_overflowed_context(calls: object) -> bool:
    """Whether the episode ended because its last model request exceeded the context.

    Such an episode ran out of its context budget: it is truncated, and the
    environment still scores the state it reached.
    """

    if not isinstance(calls, (list, tuple)) or not calls:
        return False
    last = calls[-1]
    error = last.get("error") if isinstance(last, Mapping) else getattr(last, "error", None)
    return error not in (None, False, "") and is_context_overflow_error(error)


def verifiers_trace_has_error(record: Mapping[str, object]) -> bool:
    # Modern traces expose execution standing even when no exception was saved.
    # Missing `ok` is the legacy schema, not an implicit unsuccessful episode.
    errors = record.get("errors")
    if record.get("ok") is False or (isinstance(errors, list) and bool(errors)):
        return True
    calls = record.get("calls")
    if not isinstance(calls, list):
        return False
    # A final request refused for exceeding the context is truncation, not error.
    checked = calls[:-1] if final_call_overflowed_context(calls) else calls
    return any(isinstance(call, Mapping) and call.get("error") not in (None, False, "") for call in checked)


def verifiers_trace_is_truncated(record: Mapping[str, object]) -> bool:
    """Recompute Verifiers' derived truncation property from serialized fields.

    Every ending other than ``completed`` and ``error`` is a truncation.
    """

    return episode_ending_is_truncated(verifiers_episode_ending(record))


def verifiers_episode_ending(record: Mapping[str, object], *, max_model_len: int | None = None) -> EpisodeEnding:
    """How one native Verifiers episode ended, from the serialized record alone.

    The rules, first match wins:

    1. ``error`` when the episode failed execution (``verifiers_trace_has_error``).
    2. A limit stop condition: ``max_turns`` is ``turn_limit``; ``max_input_tokens``,
       ``max_output_tokens`` and ``max_total_tokens`` are ``token_budget``; the legacy
       ``context_length`` is ``context_rejected`` and ``harness_timeout`` is ``time_limit``.
    3. ``context_rejected`` when the final model request was refused for exceeding the
       context (``final_call_overflowed_context``).
    4. When the last successful call finished with ``finish_reason == "length"``:
       ``context_limit_reply_cut`` when the reply stopped short of that call's
       ``sampling.max_tokens`` (only the context can cut it earlier) or, when
       ``max_model_len`` is known, prompt plus reply reached it; otherwise
       ``reply_token_limit`` (the per-call max_tokens cut it, or the record lacks
       the usage to tell).
    5. ``completed`` otherwise.
    """

    if verifiers_trace_has_error(record):
        return "error"
    stop = record.get("stop_condition")
    if isinstance(stop, str) and stop in _LIMIT_STOP_CONDITIONS:
        return _LIMIT_STOP_CONDITIONS[stop]
    if final_call_overflowed_context(record.get("calls")):
        return "context_rejected"
    last = _last_successful_call(record)
    if last is None or last.get("finish_reason") != "length":
        return "completed"
    return "context_limit_reply_cut" if _reply_cut_by_context(last, max_model_len) else "reply_token_limit"


def _reply_cut_by_context(call: Mapping[str, object], max_model_len: int | None) -> bool:
    usage = call.get("usage")
    usage = usage if isinstance(usage, Mapping) else {}
    completion = _nonnegative_int(usage.get("completion_tokens"))
    if completion is None:
        return False
    prompt = _nonnegative_int(usage.get("prompt_tokens"))
    if max_model_len is not None and prompt is not None and prompt + completion >= max_model_len:
        return True
    sampling = call.get("sampling")
    max_tokens = _nonnegative_int(sampling.get("max_tokens")) if isinstance(sampling, Mapping) else None
    return max_tokens is not None and completion < max_tokens


def project_verifiers_trace_facts(
    record: Mapping[str, object],
    *,
    attributes: Mapping[str, JsonValue] | None = None,
    reward_component_sources: Mapping[str, SignalSource] | None = None,
) -> TraceFactSet:
    """Project one native record into facts shared by train, OPD, and eval.

    Thinking tokens come only from each model call's ``usage.reasoning_tokens``:
    reported by the provider on API and chat-completion paths, and by the
    renderer that parsed the completion on the token-in/token-out train path.
    A trace without it records ``thinking_tokens`` as unsupported.
    """

    supplied = attributes or {}
    shared = verifiers_trace_attributes(record)
    model = _string(supplied.get("model")) or _string(shared["model"]) or ""
    trace_version = _nonnegative_int(record.get("version"))
    model_family = _identity_value(record, supplied, "model_family") or _infer_legacy_model_family(model)
    tokenizer_revision = _identity_value(record, supplied, "tokenizer_revision")
    renderer_revision = _identity_value(record, supplied, "renderer_revision")
    template_revision = _identity_value(record, supplied, "template_revision")
    is_truncated = bool(shared["is_truncated"])
    has_error = bool(shared["has_error"])
    info = record.get("info")
    info = info if isinstance(info, Mapping) else {}

    dimensions: dict[str, str | int | float | bool | None] = {
        "model": model or None,
        "model_family": model_family,
        "tokenizer_revision": tokenizer_revision,
        "renderer_revision": renderer_revision,
        "template_revision": template_revision,
        "trace_schema_version": trace_version,
        "task_type": _task_type(record),
        # The environment's own task key (what evaluation manifests select by) names the same task in
        # every run; a dataset's example id is only a row of that dataset, so it is the fallback.
        "task_id": _task_key(record) or _string(supplied.get("example_id")) or _string(info.get("example_id")),
        "prompt_group_id": _string(info.get("posttrain_prompt_group_id")),
        "rollout_step": _rollout_step(record, supplied),
        "is_truncated": is_truncated,
        "has_error": has_error,
        EPISODE_ENDING_ATTRIBUTE: _string(shared[EPISODE_ENDING_ATTRIBUTE]),
    }

    calls = _calls(record)
    input_tokens, input_complete = _usage_sum(calls, "prompt_tokens", include_cached=True)
    completion_tokens, completion_complete = _usage_sum(calls, "completion_tokens")
    reasoning_tokens, reasoning_complete = _usage_sum(calls, "reasoning_tokens")
    provenance: dict[str, str] = {
        "model_input_tokens": "provider_call_usage_sum" if input_tokens is not None else "unsupported",
        "model_calls": "structured_calls" if calls is not None else "unsupported",
        "is_truncated": "verifiers_derived_fields",
        "task_reward": "verifiers_rewards",
    }

    if reasoning_tokens is not None:
        retokenized = any(
            isinstance(call.get("usage"), Mapping)
            and cast(Mapping[str, object], call["usage"]).get("reasoning_tokens_source") == RENDERER_RETOKENIZED_TEXT
            for call in calls or ()
        )
        source = RENDERER_RETOKENIZED_TEXT if retokenized else "provider_reasoning_usage"
        provenance["thinking_tokens"] = source if reasoning_complete else f"{source}_partial"
    else:
        provenance["thinking_tokens"] = "unsupported"

    output_tokens, output_complete, output_method = _model_output_tokens(
        record,
        completion_tokens=completion_tokens,
        completion_complete=completion_complete,
        reasoning_tokens=reasoning_tokens,
        reasoning_complete=reasoning_complete,
    )
    provenance["model_output_tokens"] = output_method
    if reasoning_tokens is not None and (output_tokens is None or reasoning_tokens > output_tokens):
        reasoning_tokens = None
        reasoning_complete = False
        provenance["thinking_tokens"] = "incompatible_output_accounting"

    tool_calls, tool_method = _tool_calls(record)
    provenance["tool_calls"] = tool_method
    reward, reward_components = _reward_facts(record, reward_component_sources or {})
    if reward_components:
        provenance["reward_components"] = "verifiers_weighted_contributions"
    latency_ms = _latency_ms(calls)
    provenance["trace_latency_ms"] = "model_call_spans" if latency_ms is not None else "unsupported"

    measures: dict[str, int | float | None] = {
        "model_input_tokens": input_tokens,
        "model_output_tokens": output_tokens,
        "thinking_tokens": reasoning_tokens,
        "tool_calls": tool_calls,
        "model_calls": len(calls) if calls is not None else None,
        "trace_latency_ms": latency_ms,
        "task_reward": reward,
    }
    required_known = all(
        value is not None
        for name, value in measures.items()
        if name in {"model_output_tokens", "thinking_tokens", "tool_calls", "model_calls"}
    )
    usage_complete = input_complete and output_complete and reasoning_complete
    state = "complete" if required_known and usage_complete else "partial"
    environment_metrics, metrics_complete = _environment_metrics(record)
    if environment_metrics:
        provenance["environment_metrics"] = (
            "verifiers_native_metrics" if metrics_complete else "verifiers_native_metrics_truncated"
        )
    return TraceFactSet(
        namespace="verifiers.trace",
        calculator_version=VERIFIERS_FACT_CALCULATOR_VERSION,
        dimensions=dimensions,
        measures=measures,
        reward_components=reward_components,
        provenance=provenance,
        state=state,
        environment_metrics=environment_metrics,
    )


def _environment_metrics(record: Mapping[str, object]) -> tuple[dict[str, float], bool]:
    """The native record's numeric per-episode metrics, bounded; the second value is False when some were dropped.

    Verifiers environments report their own diagnostics here (for example a tool-use
    environment's `tool_mistakes` or `tool_unknown_id`). Names are the environment's, kept as given;
    non-numeric, non-finite and over-long entries are skipped, and no meaning is attached.
    """

    metrics = record.get("metrics")
    if not isinstance(metrics, Mapping):
        return {}, True
    kept: dict[str, float] = {}
    complete = True
    for name in sorted(str(key) for key in metrics):
        value = metrics.get(name)
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
            continue
        if not name.strip() or len(name) > 256 or any(ord(char) < 32 for char in name):
            continue
        if len(kept) >= MAX_ENVIRONMENT_METRICS:
            complete = False
            break
        kept[name] = float(value)
    return kept, complete


def _calls(record: Mapping[str, object]) -> list[Mapping[str, object]] | None:
    values = record.get("calls")
    if not isinstance(values, list):
        return None
    return [value for value in values if isinstance(value, Mapping)]


def _usage_sum(
    calls: list[Mapping[str, object]] | None,
    name: str,
    *,
    include_cached: bool = False,
) -> tuple[int | None, bool]:
    if calls is None:
        return None, False
    values: list[int] = []
    missing = 0
    for call in calls:
        usage = call.get("usage")
        if not isinstance(usage, Mapping):
            missing += 1
            continue
        value = _nonnegative_int(usage.get(name))
        if value is None:
            missing += 1
            continue
        if include_cached:
            value += _nonnegative_int(usage.get("cached_input_tokens")) or 0
        values.append(value)
    return (sum(values), missing == 0) if values else (None, False)


def _model_output_tokens(
    record: Mapping[str, object],
    *,
    completion_tokens: int | None,
    completion_complete: bool,
    reasoning_tokens: int | None,
    reasoning_complete: bool,
) -> tuple[int | None, bool, str]:
    sampled = _sampled_output_tokens(record)
    if sampled is not None:
        return sampled, True, "sampled_token_ids"
    if completion_tokens is None:
        return None, False, "unsupported"
    if reasoning_tokens is not None and reasoning_tokens > completion_tokens:
        return (
            completion_tokens + reasoning_tokens,
            completion_complete and reasoning_complete,
            "provider_visible_plus_reasoning",
        )
    return completion_tokens, completion_complete, "provider_completion_usage"


def _sampled_output_tokens(record: Mapping[str, object]) -> int | None:
    nodes = record.get("nodes")
    if not isinstance(nodes, list):
        return None
    total = 0
    observed = False
    for node in nodes:
        if not isinstance(node, Mapping) or node.get("sampled") is False:
            continue
        message = node.get("message")
        if not isinstance(message, Mapping) or message.get("role") != "assistant":
            continue
        token_ids = node.get("token_ids")
        mask = node.get("mask")
        if not isinstance(token_ids, list) or not isinstance(mask, list) or len(token_ids) != len(mask):
            return None
        # Managed evaluation traces can retain the assistant message and
        # provider usage while omitting token arrays altogether.  An empty
        # array is absence of sampled-token evidence, not proof that the
        # model emitted zero tokens; fall back to provider completion usage.
        if not token_ids:
            return None
        total += sum(value is True for value in mask)
        observed = True
    return total if observed else None


def _tool_calls(record: Mapping[str, object]) -> tuple[int | None, str]:
    direct = _nonnegative_int(record.get("num_tool_calls"))
    if direct is not None:
        return direct, "native_count"
    nodes = record.get("nodes")
    if not isinstance(nodes, list):
        return None, "unsupported"
    count = 0
    for node in nodes:
        if not isinstance(node, Mapping) or node.get("sampled") is False:
            continue
        message = node.get("message")
        if not isinstance(message, Mapping) or message.get("role") != "assistant":
            continue
        calls = message.get("tool_calls")
        if isinstance(calls, list):
            count += len(calls)
    return count, "structured_assistant_calls"


def _reward_facts(
    record: Mapping[str, object],
    sources: Mapping[str, SignalSource],
) -> tuple[float | None, tuple[TraceRewardComponent, ...]]:
    rewards = record.get("rewards")
    if not isinstance(rewards, Mapping):
        return None, ()
    total = 0.0
    observed = False
    components: list[TraceRewardComponent] = []
    for raw_name, value in rewards.items():
        name = raw_name if isinstance(raw_name, str) and raw_name else None
        score = None
        weight = None
        contribution = _number(value)
        if contribution is None and isinstance(value, Mapping):
            score = _number(value.get("score"))
            weight = _number(value.get("weight"))
            contribution = score * (weight if weight is not None else 1.0) if score is not None else None
        if contribution is not None:
            total += contribution
            observed = True
            if name is not None:
                components.append(
                    TraceRewardComponent(
                        name=name,
                        contribution=contribution,
                        score=score,
                        weight=weight,
                        source=sources.get(name, SignalSource()),
                    )
                )
    scalar = total if observed and math.isfinite(total) and not verifiers_trace_has_error(record) else None
    return scalar, tuple(components)


def _latency_ms(calls: list[Mapping[str, object]] | None) -> float | None:
    if calls is None:
        return None
    duration = 0.0
    observed = False
    for call in calls:
        time_span = call.get("time")
        if not isinstance(time_span, Mapping):
            continue
        start = _number(time_span.get("start"))
        end = _number(time_span.get("end"))
        if start is not None and end is not None and end >= start:
            duration += end - start
            observed = True
    return duration * 1000 if observed else None


def _rollout_step(record: Mapping[str, object], attributes: Mapping[str, JsonValue]) -> int | None:
    explicit = _nonnegative_int(attributes.get("optimizer_step"))
    if explicit is not None:
        return explicit
    run = record.get("run")
    if not isinstance(run, Mapping) or run.get("type") != "train":
        return None
    return _nonnegative_int(run.get("step"))


def _task_type(record: Mapping[str, object]) -> str | None:
    task = record.get("task")
    return _string(task.get("type")) if isinstance(task, Mapping) else None


def _task_key(record: Mapping[str, object]) -> str | None:
    task = record.get("task")
    return _string(task.get("key")) if isinstance(task, Mapping) else None


def _model(record: Mapping[str, object]) -> str:
    agent = record.get("agent")
    if not isinstance(agent, Mapping):
        return ""
    direct = _string(agent.get("model"))
    if direct:
        return direct
    config = agent.get("config")
    if not isinstance(config, Mapping):
        return ""
    model = config.get("model")
    if isinstance(model, Mapping):
        return _string(model.get("model")) or ""
    return _string(model) or ""


def _identity_value(
    record: Mapping[str, object],
    attributes: Mapping[str, JsonValue],
    name: str,
) -> str | None:
    direct = _string(attributes.get(name))
    if direct:
        return direct
    info = record.get("info")
    return _string(info.get(name)) if isinstance(info, Mapping) else None


def _infer_legacy_model_family(model: str) -> str | None:
    return "qwen3.5" if "qwen3.5" in model.lower() else None


def _last_successful_call(record: Mapping[str, object]) -> Mapping[str, object] | None:
    calls = _calls(record)
    if calls is None:
        return None
    return next((call for call in reversed(calls) if not call.get("error")), None)


def _nonnegative_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _number(value: object) -> float | None:
    if isinstance(value, int | float) and not isinstance(value, bool):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def _string(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


__all__ = [
    "RENDERER_RETOKENIZED_TEXT",
    "VERIFIERS_FACT_CALCULATOR_VERSION",
    "final_call_overflowed_context",
    "is_context_overflow_error",
    "project_verifiers_trace_facts",
    "verifiers_episode_ending",
    "verifiers_trace_attributes",
    "verifiers_trace_has_error",
    "verifiers_trace_is_truncated",
]
