"""Provider-neutral Observatory query, projection, trace, and analysis service."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import re
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Any, Literal, cast

from posttrain.advisor import ArchitectureLoader
from posttrain.common import JsonValue
from posttrain.tracking import (
    EventRecord,
    MetricPoint,
    MetricSeries,
    NoteSource,
    ProjectSql,
    ProjectSqlError,
    ProjectSqlUnavailable,
    RunDataSource,
    RunDetail,
    RunNote,
    RunQuery,
    TraceAggregateBucket,
    TraceFactAggregate,
    TraceFactsQuery,
    TraceQuery,
)

from .configuration import configuration_review
from .discovery import TrackioSourceDiscovery
from .evaluation_contracts import read_evaluation_contract
from .evaluations import EvaluationIndex, EvaluationTaskScores, evaluation_index, evaluation_tasks
from .execution_targets import execution_target_capacity, execution_target_contexts
from .metric_catalog import CATALOG_BY_METRIC, COLLECTION_TIME_METRIC, DERIVED_COLLECTION_METRICS
from .models import (
    BackendRuntimeSummary,
    ChartView,
    ComparisonDifference,
    ComparisonRow,
    EvaluationBreakdownSpec,
    EvaluationFacetSpec,
    EvaluationMetadata,
    EvaluationMetricDefinition,
    EvaluationRunView,
    EvaluationSuccessDefinition,
    EvidenceCompleteness,
    EvidenceRequirement,
    GenericRunView,
    GRPOAccelerationEvidence,
    GRPOProjection,
    GRPORolloutPopulation,
    GRPOSamplingEvidence,
    GRPOSamplingStep,
    InferenceTimingStageSummary,
    InferenceTimingSummary,
    LocatedRunSummary,
    MetricCatalog,
    MetricNamespace,
    MetricSeriesQuery,
    MetricSeriesSet,
    PromptGroupRewardView,
    RolloutBehaviorView,
    RolloutTimeView,
    RunAlert,
    RunComparison,
    RunDelta,
    RunLocator,
    RunView,
    RunViewResponse,
    SemanticSummaryRequest,
    SemanticSummaryResult,
    SeriesTip,
    ServingBenchmarkRunView,
    ServingCapacityRunRow,
    ServingCapacityWorkPackageView,
    ServingContenderView,
    ServingParetoPoint,
    SourceRefreshStatus,
    SourceSummary,
    SummaryChange,
    SummaryValue,
    SystemMetricGroup,
    SystemMetricSummary,
    SystemMetricsView,
    TraceDetail,
    TraceEvaluationView,
    TraceFilterOptions,
    TraceOutcome,
    TraceSummary,
    TraceSummaryPage,
    ViewMode,
    WorkPackageView,
)
from .note_render import RenderedNote
from .redaction import RedactionPolicy
from .rollout_time import PayloadAggregate, refresh_rollout_time_buckets, rollout_time_view
from .run_cards import TemplateSet
from .run_notes import (
    NoteAddRequest,
    NoteDeleteRequest,
    NoteReviseRequest,
    NoteStoreFactory,
    RenderedRunNote,
    RunNotes,
)
from .runtime_phases import project_runtime_phases
from .semantic import SemanticAnalysisService, SemanticSummaryProvider
from .semantic_layer.describe import SemanticDescription
from .semantic_layer.query import SemanticQuery, SemanticResult, SqlQuery
from .serving_capacity import project_serving_benchmark
from .sources import RunSourceRegistry
from .telemetry import (
    DEFAULT_TELEMETRY_DEFINITIONS,
    GROUP_POLICY_JOB_KINDS,
    ChartDefinition,
    EvidenceCondition,
    HealthRuleDefinition,
    JobTelemetryDefinition,
)
from .traces import (
    filtered_trace_summary_page,
    newer_trace_summaries,
    prompt_group_reward_view,
    rollout_behavior_view,
    trace_evaluation_view,
    trace_filter_options,
    trace_summary_page,
    trace_summary_population,
)
from .traces import get_trace_detail as load_trace_detail


def _reduce(series: MetricSeries, reducer: str, window: int | None = None) -> float | None:
    values = [point.value for point in series.points]
    if window is not None:
        values = values[-window:]
    if not values:
        return None
    reducers = {
        "last": lambda: values[-1],
        "min": lambda: min(values),
        "max": lambda: max(values),
        "mean": lambda: fmean(values),
        "sum": lambda: sum(values),
    }
    try:
        return reducers[reducer]()
    except KeyError as error:
        raise ValueError(f"unsupported telemetry reducer: {reducer}") from error


def _selection_identity(value: object) -> tuple[str | None, str | None]:
    if not isinstance(value, Mapping):
        return None, None
    selection_id = value.get("selection_id")
    revision = value.get("revision")
    return (
        selection_id if isinstance(selection_id, str) else None,
        revision if isinstance(revision, str) else None,
    )


def _evaluation_population_identity(view: EvaluationRunView | RunView) -> dict[str, str]:
    """Return the immutable population identity required for evaluation comparison."""

    inputs = view.resolved_inputs
    contract = read_evaluation_contract(inputs)
    environment = inputs.get("environment")
    resolved = environment.get("resolved") if isinstance(environment, Mapping) else None
    activation = resolved.get("activation") if isinstance(resolved, Mapping) else None
    config = activation.get("config") if isinstance(activation, Mapping) else None
    taskset = config.get("taskset") if isinstance(config, Mapping) else None
    if contract.state == "versioned":
        contract_taskset = contract.population.get("taskset")
        if isinstance(contract_taskset, Mapping):
            taskset = contract_taskset
        manifest = contract.signal_manifest
        reward_components = manifest.get("reward_components")
        observation = manifest.get("observation")
        aggregation = contract.plan.get("aggregation")
        comparison = contract.plan.get("comparison")
        success = contract.plan.get("success")
    else:
        reward_components = resolved.get("reward_components") if isinstance(resolved, Mapping) else None
        observation = resolved.get("observation") if isinstance(resolved, Mapping) else None
        aggregation = {}
        comparison = {}
        success = {}
    taskset_json = json.dumps(taskset or {}, sort_keys=True, separators=(",", ":"))
    reward_json = json.dumps(reward_components or [], sort_keys=True, separators=(",", ":"))
    observation_json = json.dumps(observation or {}, sort_keys=True, separators=(",", ":"))
    source_revision = (
        contract.environment.get("source_revision")
        if contract.state == "versioned"
        else (resolved.get("source_revision") if isinstance(resolved, Mapping) else None)
    )
    package = (
        contract.environment.get("package")
        if contract.state == "versioned"
        else (resolved.get("package") if isinstance(resolved, Mapping) else None)
    )
    return {
        "job_kind": view.run.job_kind,
        # The plan and environment selection IDs are orchestration wrappers and
        # may differ between model qualification packages. Their immutable
        # taskset, source revision, and native metric schema are the population.
        "environment_source_revision": source_revision if isinstance(source_revision, str) else "missing",
        "environment_package": package if isinstance(package, str) else "missing",
        "taskset": taskset_json,
        "reward_components": reward_json,
        # Score and facet semantics are part of the logical evaluation
        # population.  Runs cannot be compared when they interpret the same
        # raw trace values through different environment declarations.
        "observation": observation_json,
        "aggregation": json.dumps(aggregation or {}, sort_keys=True, separators=(",", ":")),
        "comparison": json.dumps(comparison or {}, sort_keys=True, separators=(",", ":")),
        "success": json.dumps(success or {}, sort_keys=True, separators=(",", ":")),
        "evaluation_contract": json.dumps(
            {
                "id": contract.contract_id,
                "version": contract.contract_version,
                "state": contract.state,
            },
            sort_keys=True,
            separators=(",", ":"),
        ),
    }


def _evaluation_population_key(view: EvaluationRunView | RunView) -> str:
    identity = json.dumps(_evaluation_population_identity(view), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(identity.encode()).hexdigest()


def _humanize_name(value: str) -> str:
    label = " ".join(part.capitalize() for part in value.replace("_", " ").replace("-", " ").split())
    for source, target in (("Ifeval", "IFEval"), ("Gsm8k", "GSM8K"), ("Mmlu", "MMLU")):
        label = label.replace(source, target)
    return label


def _string_value(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _evaluation_success(value: object) -> EvaluationSuccessDefinition | None:
    if not isinstance(value, Mapping):
        return None
    source = value.get("source")
    predicate = value.get("predicate")
    if not isinstance(source, Mapping) or not isinstance(predicate, Mapping):
        return None
    success_id = _string_value(value.get("id"))
    label = _string_value(value.get("label"))
    namespace = _string_value(source.get("namespace"))
    signal = _string_value(source.get("name"))
    operator = _string_value(predicate.get("operator"))
    threshold = predicate.get("value")
    upper = predicate.get("upper")
    tolerance = predicate.get("tolerance", 0.0)
    missing = _string_value(value.get("missing")) or "error"
    if (
        success_id is None
        or label is None
        or namespace not in {"reward", "metric"}
        or signal is None
        or operator not in {"eq", "gt", "gte", "lt", "lte", "between"}
        or not isinstance(threshold, int | float)
        or isinstance(threshold, bool)
        or (upper is not None and (not isinstance(upper, int | float) or isinstance(upper, bool)))
        or not isinstance(tolerance, int | float)
        or isinstance(tolerance, bool)
        or missing not in {"error", "exclude"}
    ):
        return None
    return EvaluationSuccessDefinition(
        id=success_id,
        label=label,
        namespace=cast(Literal["reward", "metric"], namespace),
        signal=signal,
        operator=cast(Literal["eq", "gt", "gte", "lt", "lte", "between"], operator),
        value=float(threshold),
        upper=float(upper) if upper is not None else None,
        tolerance=float(tolerance),
        missing=cast(Literal["error", "exclude"], missing),
    )


def _evaluation_metadata(inputs: Mapping[str, JsonValue]) -> EvaluationMetadata | None:
    contract = read_evaluation_contract(inputs)
    environment = inputs.get("environment")
    resolved = environment.get("resolved") if isinstance(environment, Mapping) else None
    if not isinstance(resolved, Mapping):
        return None
    taskset = resolved.get("activation")
    config = taskset.get("config") if isinstance(taskset, Mapping) else None
    taskset = config.get("taskset") if isinstance(config, Mapping) else None
    taskset = taskset if isinstance(taskset, Mapping) else {}
    contract_environment = contract.environment
    contract_population = contract.population
    contract_taskset = contract_population.get("taskset")
    contract_dataset = contract_population.get("dataset")
    if contract.state == "versioned" and isinstance(contract_taskset, Mapping):
        taskset = contract_taskset
    package = _string_value(contract_environment.get("package")) or _string_value(resolved.get("package"))
    category = _string_value(contract_environment.get("category")) or _string_value(resolved.get("category"))
    dataset_identity = contract_dataset if isinstance(contract_dataset, Mapping) else {}
    dataset = (
        _string_value(dataset_identity.get("id"))
        or _string_value(taskset.get("dataset_repo"))
        or _string_value(taskset.get("repository"))
    )
    dataset_revision = (
        _string_value(dataset_identity.get("revision"))
        or _string_value(taskset.get("dataset_revision"))
        or _string_value(taskset.get("revision"))
    )
    split = _string_value(dataset_identity.get("split")) or _string_value(taskset.get("split"))
    source_revision = _string_value(contract_environment.get("source_revision")) or _string_value(
        resolved.get("source_revision")
    )
    if contract.state == "versioned":
        manifest = contract.signal_manifest
        reward_components = manifest.get("reward_components")
        observation = manifest.get("observation")
    elif contract.state == "legacy":
        reward_components = resolved.get("reward_components")
        observation = resolved.get("observation")
    else:
        reward_components = None
        observation = None
    rewards = (
        tuple(value for value in reward_components if isinstance(value, str))
        if isinstance(reward_components, list)
        else ()
    )
    observation = observation if isinstance(observation, Mapping) else {}
    configured_primary = _string_value(observation.get("primary_metric"))
    configured_primary_label = _string_value(observation.get("primary_metric_label"))
    configured_pass_rate = _string_value(observation.get("pass_rate_metric"))
    success_definition = (
        _evaluation_success(contract.plan.get("success"))
        if contract.contract_version is not None and contract.contract_version >= 2
        else None
    )
    raw_facets = observation.get("facets")
    facet_specs = (
        tuple(
            EvaluationFacetSpec(
                field=field,
                dimension=dimension,
                label=label,
                transform=cast(
                    Literal["identity", "prefix_before_colon"],
                    transform if transform in {"identity", "prefix_before_colon"} else "identity",
                ),
            )
            for item in raw_facets
            if isinstance(item, Mapping)
            if (field := _string_value(item.get("field"))) is not None
            if (dimension := _string_value(item.get("dimension"))) is not None
            if (label := _string_value(item.get("label"))) is not None
            for transform in [_string_value(item.get("transform")) or "identity"]
        )
        if isinstance(raw_facets, list)
        else ()
    )
    raw_breakdowns = contract.plan.get("breakdowns") if contract.contract_version == 3 else None
    breakdown_specs = (
        tuple(
            EvaluationBreakdownSpec(
                id=breakdown_id,
                label=label,
                dimensions=cast(tuple[str, str], tuple(dimensions)),
                presentation="matrix",
                multi_value=cast(
                    Literal["reject", "cross"],
                    multi_value if multi_value in {"reject", "cross"} else "reject",
                ),
                missing=cast(
                    Literal["exclude", "bucket"],
                    missing if missing in {"exclude", "bucket"} else "exclude",
                ),
            )
            for item in raw_breakdowns
            if isinstance(item, Mapping)
            if (breakdown_id := _string_value(item.get("id"))) is not None
            if (label := _string_value(item.get("label"))) is not None
            if isinstance((dimensions := item.get("dimensions")), list)
            and len(dimensions) == 2
            and all(isinstance(dimension, str) and dimension for dimension in dimensions)
            for multi_value in [_string_value(item.get("multi_value")) or "reject"]
            for missing in [_string_value(item.get("missing")) or "exclude"]
        )
        if isinstance(raw_breakdowns, list)
        else ()
    )
    primary = configured_primary or (rewards[0] if rewards else None)
    # A pass rate is a verifier claim, not a property Observatory may infer
    # from a continuous reward or a transport-level completion flag.
    pass_rate_metric = success_definition.signal if success_definition is not None else configured_pass_rate
    metric_names = tuple(
        dict.fromkeys((*rewards, *(value for value in (configured_primary, pass_rate_metric) if value)))
    )
    metrics = tuple(
        EvaluationMetricDefinition(
            name=name,
            label=(
                success_definition.label
                if success_definition is not None and name == success_definition.signal
                else _humanize_name(name)
            ),
            role=(
                "primary_reward" if name == primary else "success" if name == pass_rate_metric else "reward_component"
            ),
        )
        for name in metric_names
    )
    selection_id, _ = _selection_identity(environment)
    key = package or selection_id or "evaluation"
    return EvaluationMetadata(
        key=key,
        label=_humanize_name(package or selection_id or "evaluation"),
        category=category,
        package=package,
        dataset=dataset,
        dataset_revision=dataset_revision,
        split=split,
        source_revision=source_revision,
        primary_metric=primary,
        primary_metric_label=configured_primary_label or (_humanize_name(primary) if primary else None),
        pass_rate_metric=pass_rate_metric,
        pass_rate_basis=(
            f"{success_definition.namespace}.{success_definition.signal} "
            f"{success_definition.operator} {success_definition.value:g}"
            if success_definition is not None
            else "configured binary metric"
            if configured_pass_rate
            else None
        ),
        success_definition=success_definition,
        contract_id=contract.contract_id,
        contract_version=contract.contract_version,
        contract_state=contract.state,
        facet_specs=facet_specs,
        breakdown_specs=breakdown_specs,
        metrics=metrics,
    )


def _evaluation_expected_traces(
    inputs: Mapping[str, JsonValue],
    *,
    fallback: int | None,
) -> int | None:
    """Return the frozen population size instead of a lagging live trace count."""

    contract = read_evaluation_contract(inputs)
    if contract.state == "versioned":
        num_tasks = contract.population.get("num_tasks")
        num_rollouts = contract.population.get("num_rollouts", 1)
        if (
            isinstance(num_tasks, int)
            and not isinstance(num_tasks, bool)
            and num_tasks > 0
            and isinstance(num_rollouts, int)
            and not isinstance(num_rollouts, bool)
            and num_rollouts > 0
        ):
            return num_tasks * num_rollouts
    return fallback if fallback is not None and fallback > 0 else None


@dataclass(frozen=True, slots=True)
class _TraceReadContext:
    detail: RunDetail
    trace_type: str
    expires_at: float


def _comparison_context(view: EvaluationRunView | RunView) -> dict[str, JsonValue]:
    inputs = view.resolved_inputs
    model_id, model_revision = _selection_identity(inputs.get("model"))
    inference = inputs.get("evaluation_inference") or inputs.get("inference")
    inference_id, inference_revision = _selection_identity(inference)
    environment_id, environment_revision = _selection_identity(inputs.get("environment"))
    return {
        "model": model_id,
        "model_revision": model_revision,
        "inference": inference_id,
        "inference_revision": inference_revision,
        "environment": environment_id,
        "environment_revision": environment_revision,
    }


TRAINING_COMPARISON_INPUTS: tuple[tuple[str, str], ...] = (
    ("model", "Model"),
    ("reward_function", "Reward function"),
    ("environment", "Environment"),
    ("task_mix", "Task mix"),
    ("tasks", "Tasks"),
    ("max_turns", "Turns per episode"),
    ("reply_tokens", "Reply token budget"),
    ("prompts_per_collection", "Prompt groups per collection"),
    ("rollouts_per_prompt", "Rollouts per prompt group"),
    ("updates_per_collection", "Updates per collection"),
    ("collections", "Collections recorded"),
)
"""Training inputs shown beside a comparison, and flagged when they differ (`collections` is progress, not flagged)."""


def _nested(value: object, *path: str) -> JsonValue:
    for key in path:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return cast(JsonValue, value) if isinstance(value, str | int | float | bool) or value is None else None


def _training_comparison_context(view: RunView) -> dict[str, JsonValue]:
    """The inputs that decide what a training run's reward, step and time mean."""

    inputs = view.resolved_inputs
    environment = inputs.get("environment")
    starts = view.collection_steps
    spans = [later - earlier for earlier, later in zip(starts, starts[1:], strict=False)]
    reward_points = next(
        (series.points for chart in view.charts for series in chart.series if series.name == "train/rl/reward_mean"),
        (),
    )
    return {
        "model": _selection_identity(inputs.get("model"))[0],
        "reward_function": _selection_identity(inputs.get("reward_projection"))[0],
        "environment": _selection_identity(environment)[0],
        "task_mix": _nested(environment, "resolved", "parameters", "task_mix_id"),
        "tasks": _nested(environment, "resolved", "num_tasks"),
        "max_turns": _nested(environment, "resolved", "parameters", "max_turns"),
        "reply_tokens": _nested(inputs.get("rollout_inference"), "resolved", "sampling", "max_tokens")
        or _nested(environment, "resolved", "sampling", "max_tokens"),
        "prompts_per_collection": _nested(inputs.get("settings"), "resolved", "num_prompts_per_step"),
        "rollouts_per_prompt": _nested(inputs.get("settings"), "resolved", "num_generations"),
        "updates_per_collection": max(set(spans), key=spans.count) if spans else 1,
        "collections": len(starts) or len(reward_points),
    }


def _training_differences(contexts: Sequence[Mapping[str, JsonValue]]) -> tuple[ComparisonDifference, ...]:
    return tuple(
        ComparisonDifference(key=key, label=label, values=tuple(context.get(key) for context in contexts))
        for key, label in TRAINING_COMPARISON_INPUTS
        if key != "collections" and len({json.dumps(context.get(key)) for context in contexts}) > 1
    )


def _presentation_metric_series(series: MetricSeries) -> MetricSeries:
    """Drop reducer-only point metadata from chart payloads.

    Logical replay projection has already consumed ``source_step`` and the UI
    charts render only value, step, and observation time. Repeating attributes
    on every chart point made ordinary run views megabytes larger without
    changing anything visible.
    """

    return MetricSeries(
        name=series.name,
        points=tuple(point.model_copy(update={"attributes": {}}) for point in series.points),
    )


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int((len(ordered) - 1) * percentile + 0.5)))
    return ordered[index]


async def _inference_timing_summary(
    source: RunDataSource,
    run_id: str,
) -> InferenceTimingSummary | None:
    values: dict[str, list[float]] = {
        "queue": [],
        "prefill": [],
        "decode": [],
        "engine_e2e": [],
    }
    cursor: str | None = None
    requests = 0
    while True:
        page = await source.traces(
            run_id,
            TraceQuery(trace_type="inference", cursor=cursor, limit=1000),
        )
        for trace in page.items:
            request_has_timing = False
            for stage in values:
                value = trace.payload.get(f"{stage}_seconds")
                if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
                    values[stage].append(float(value) * 1000)
                    request_has_timing = True
            requests += int(request_has_timing)
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
    if requests == 0:
        return None
    labels = {
        "queue": "Queue",
        "prefill": "Prefill",
        "decode": "Decode",
        "engine_e2e": "Engine end-to-end",
    }
    stages = tuple(
        InferenceTimingStageSummary(
            stage=stage,  # type: ignore[arg-type]
            label=labels[stage],
            samples=len(stage_values),
            mean_ms=fmean(stage_values),
            p50_ms=_percentile(stage_values, 0.50),
            p95_ms=_percentile(stage_values, 0.95),
        )
        for stage, stage_values in values.items()
        if stage_values
    )
    return InferenceTimingSummary(requests=requests, stages=stages)


def _metric_summary(
    series: Mapping[str, MetricSeries],
    *,
    key: str,
    label: str,
    metric: str,
    reducer: str = "last",
    unit: str | None = None,
) -> SummaryValue:
    value = _reduce(series.get(metric, MetricSeries(name=metric)), reducer)
    return SummaryValue(
        key=key,
        label=label,
        metric=metric,
        state="available" if value is not None else "missing",
        value=value,
        unit=unit,
    )


_FACT_TRACE_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


async def _with_fact_counts(source: object, summaries: tuple[TraceSummary, ...]) -> tuple[TraceSummary, ...]:
    """Fill a page's token and turn counts from the traces' stored facts.

    The native payload reports thinking tokens only when the provider's usage
    does, which training rollouts do not; the fact calculator counts them with
    the model's renderer when the trace is written. One bounded SQL read per
    page; a source without project SQL keeps the payload-derived values.
    """

    missing = [
        item.external_id
        for item in summaries
        if (item.thinking_tokens is None or item.model_calls is None) and _FACT_TRACE_ID.match(item.external_id)
    ]
    if not missing or not isinstance(source, ProjectSql):
        return summaries
    ids = ", ".join(f"'{external_id}'" for external_id in missing)
    try:
        result = await source.project_sql(
            "select external_id, fact_thinking_tokens, fact_model_output_tokens, fact_model_calls "
            f"from traces where external_id in ({ids})",
            max_rows=len(missing),
        )
    except (ProjectSqlUnavailable, ProjectSqlError):
        return summaries
    facts = {str(row[0]): row[1:] for row in result.rows}

    def counted(value: JsonValue) -> int | None:
        return int(value) if isinstance(value, int | float) and not isinstance(value, bool) and value >= 0 else None

    enriched = []
    for item in summaries:
        row = facts.get(item.external_id)
        if row is None:
            enriched.append(item)
            continue
        thinking, output, calls = (counted(value) for value in row)
        completion = item.completion_tokens if item.completion_tokens is not None else output
        thinking = item.thinking_tokens if item.thinking_tokens is not None else thinking
        response = item.response_tokens
        if response is None and completion is not None and thinking is not None:
            response = max(0, completion - thinking)
        enriched.append(
            item.model_copy(
                update={
                    "thinking_tokens": thinking,
                    "completion_tokens": completion,
                    "response_tokens": response,
                    "model_calls": item.model_calls if item.model_calls is not None else calls,
                }
            )
        )
    return tuple(enriched)


def _grpo_projection(
    resolved_inputs: Mapping[str, JsonValue],
    series: Mapping[str, MetricSeries],
    events: tuple[EventRecord, ...],
) -> GRPOProjection:
    algorithm = next(
        (
            value.lower()
            for value in _config_values(dict(resolved_inputs), "algorithm")
            if isinstance(value, str) and value
        ),
        None,
    )
    # OLMo 3 GRPO selects active refill through its algorithm; SAMPO always
    # refills. Either way the run's own active-sampling series are the evidence.
    active_series = series.get("train/rl/active_sampling_retained_fraction")
    olmo_active = _condition_active("olmo3_algorithm_enabled", resolved_inputs, series) or bool(
        active_series and active_series.points
    )
    dynamic = any(
        series.get(metric, MetricSeries(name=metric)).points
        for metric in (
            "train/rl/dynamic_sampling_candidate_batches",
            "train/rl/dynamic_sampling_retained_fraction",
        )
    )
    strategy: Literal["standard", "dynamic", "olmo3_active"] = (
        "olmo3_active" if olmo_active else "dynamic" if dynamic else "standard"
    )
    num_generations = _config_positive_int(resolved_inputs, "num_generations") or 1
    controller_steps = _with_retained_groups(_adaptive_sampling_steps(series, events), series, num_generations)

    def active_group_summary(*, key: str, label: str, metric: str) -> SummaryValue:
        # Whole-run total: every step's sampled or kept groups, not the latest step alone.
        raw = _metric_summary(series, key=key, label=label, metric=metric, reducer="sum")
        value = raw.value
        return raw.model_copy(
            update={"value": float(value) / num_generations if isinstance(value, int | float) else None}
        )

    generated_groups = active_group_summary(
        key="generated_groups",
        label="Candidate task groups",
        metric="train/rl/active_sampling_candidate_groups_generated",
    )
    retained_groups = active_group_summary(
        key="retained_groups",
        label="Retained task groups",
        metric="train/rl/active_sampling_candidate_groups_retained",
    )
    retained_fraction = _metric_summary(
        series,
        key="retained_fraction",
        label="Candidate retention",
        metric=(
            "train/rl/active_sampling_retained_fraction"
            if olmo_active
            else "train/rl/dynamic_sampling_retained_fraction"
        ),
        unit="ratio",
    )
    zero_variance = _metric_summary(
        series,
        key="candidate_zero_variance" if olmo_active else "training_zero_variance",
        label="Candidate zero-variance groups" if olmo_active else "Training zero-variance groups",
        metric="train/rl/group_zero_variance_fraction",
        unit="ratio",
    )
    sampled, trained = generated_groups.value, retained_groups.value
    if olmo_active and isinstance(sampled, float) and sampled > 0 and isinstance(trained, float):
        # The trainer's zero-variance series averages each refill round's tied
        # fraction, which matches neither the sampled nor the trained population.
        # Over a whole run, kept and tied groups partition everything sampled.
        kept = trained / sampled
        retained_fraction = retained_fraction.model_copy(
            update={"value": kept, "state": "available", "metric": retained_groups.metric}
        )
        zero_variance = zero_variance.model_copy(
            update={"value": 1 - kept, "state": "available", "metric": retained_groups.metric}
        )

    return GRPOProjection(
        rollout_population=GRPORolloutPopulation(
            requested=_metric_summary(
                series, key="requested", label="Requested", metric="train/rl/rollouts_requested", reducer="sum"
            ),
            attempted=_metric_summary(
                series, key="attempted", label="Attempted", metric="train/rl/rollouts_attempted", reducer="sum"
            ),
            completed=_metric_summary(
                series, key="completed", label="Completed", metric="train/rl/rollouts_completed", reducer="sum"
            ),
            failed=_metric_summary(
                series, key="failed", label="Failed", metric="train/rl/rollouts_failed", reducer="sum"
            ),
            truncated=_metric_summary(
                series, key="truncated", label="Truncated", metric="train/rl/rollouts_truncated", reducer="sum"
            ),
            unscorable=_metric_summary(
                series, key="unscorable", label="Unscorable", metric="train/rl/rollouts_unscorable", reducer="sum"
            ),
            missing=_metric_summary(
                series, key="missing", label="Missing", metric="train/rl/rollouts_missing", reducer="sum"
            ),
        ),
        acceleration=GRPOAccelerationEvidence(
            mtp_selected=_condition_active("mtp_rollout_enabled", resolved_inputs, series),
            quantized_kv_cache_selected=_condition_active("quantized_kv_cache", resolved_inputs, series),
            speculative_acceptance=_metric_summary(
                series,
                key="speculative_acceptance",
                label="MTP acceptance",
                metric="serve/backend/speculative_acceptance_rate",
                unit="ratio",
            ),
            accepted_speculative_length=_metric_summary(
                series,
                key="accepted_speculative_length",
                label="Accepted length",
                metric="serve/backend/speculative_accepted_length",
                unit="tokens",
            ),
            kv_cache_peak_usage=_metric_summary(
                series,
                key="kv_cache_peak_usage",
                label="Peak KV-cache usage",
                metric="serve/backend/kv_cache_peak_usage_ratio",
                unit="ratio",
            ),
        ),
        sampling=GRPOSamplingEvidence(
            strategy=strategy,
            algorithm=algorithm,
            adaptive_controller=bool(controller_steps),
            zero_variance_scope="candidate" if olmo_active else "training",
            zero_variance=zero_variance,
            retained_fraction=retained_fraction,
            generation_rounds=_metric_summary(
                series,
                key="generation_rounds",
                label="Refill rounds",
                metric="train/rl/active_sampling_generation_rounds",
                reducer="mean",
            ),
            generated_groups=generated_groups,
            retained_groups=retained_groups,
            steps=controller_steps,
        ),
    )


_CURRICULUM_METRIC_FIELDS = {
    "train/rl/curriculum/candidate_groups": "candidate_groups",
    "train/rl/curriculum/unique_tasks": "unique_tasks",
    "train/rl/curriculum/new_tasks": "new_tasks",
    "train/rl/curriculum/discovery_reserved": "discovery_reserved",
    "train/rl/curriculum/discovery_fulfilled": "discovery_fulfilled",
    "train/rl/curriculum/duplicate_fallbacks": "duplicate_fallbacks",
}


def _with_retained_groups(
    steps: tuple[GRPOSamplingStep, ...],
    series: Mapping[str, MetricSeries],
    num_generations: int,
) -> tuple[GRPOSamplingStep, ...]:
    """Attach each step's kept-group count from the trainer's active-sampling rows."""

    metric = "train/rl/active_sampling_candidate_groups_retained"
    kept_rows: dict[int, float] = {}
    for point in series.get(metric, MetricSeries(name=metric)).points:
        if point.step is not None and point.step >= 0:
            kept_rows[point.step] = float(point.value)
    return tuple(
        step.model_copy(update={"retained_groups": round(kept_rows[step.step] / num_generations)})
        if step.step in kept_rows
        else step
        for step in steps
    )


def _adaptive_sampling_steps(
    series: Mapping[str, MetricSeries],
    events: tuple[EventRecord, ...],
) -> tuple[GRPOSamplingStep, ...]:
    metric_steps = _adaptive_sampling_metric_steps(series)
    if metric_steps:
        return metric_steps
    return _adaptive_sampling_event_steps(events)


def _adaptive_sampling_metric_steps(series: Mapping[str, MetricSeries]) -> tuple[GRPOSamplingStep, ...]:
    rows: dict[int, dict[str, object]] = {}

    def row_for(step: int) -> dict[str, object]:
        return rows.setdefault(
            step,
            {
                "candidate_groups": 0,
                "unique_tasks": 0,
                "new_tasks": 0,
                "discovery_reserved": 0,
                "discovery_fulfilled": 0,
                "duplicate_fallbacks": 0,
                "refill_rounds": 0,
                "class_counts": defaultdict(int),
            },
        )

    for metric, field in _CURRICULUM_METRIC_FIELDS.items():
        for point in series.get(metric, MetricSeries(name=metric)).points:
            if point.step is None or point.step < 0:
                continue
            row = row_for(point.step)
            row[field] = cast(int, row[field]) + max(0, int(point.value))

    refill_metric = "train/rl/curriculum/refill_round"
    for point in series.get(refill_metric, MetricSeries(name=refill_metric)).points:
        if point.step is None or point.step < 0:
            continue
        row = row_for(point.step)
        row["refill_rounds"] = max(cast(int, row["refill_rounds"]), max(0, int(point.value)))

    class_metric = "train/rl/curriculum/class_candidate_groups"
    for point in series.get(class_metric, MetricSeries(name=class_metric)).points:
        class_id = point.attributes.get("class_id")
        if point.step is None or point.step < 0 or not isinstance(class_id, str) or not class_id:
            continue
        row = row_for(point.step)
        cast(defaultdict[str, int], row["class_counts"])[class_id] += max(0, int(point.value))

    return tuple(
        GRPOSamplingStep(
            step=step,
            candidate_groups=cast(int, row["candidate_groups"]),
            unique_tasks=cast(int, row["unique_tasks"]),
            new_tasks=cast(int, row["new_tasks"]),
            discovery_reserved=cast(int, row["discovery_reserved"]),
            discovery_fulfilled=cast(int, row["discovery_fulfilled"]),
            duplicate_fallbacks=cast(int, row["duplicate_fallbacks"]),
            refill_rounds=cast(int, row["refill_rounds"]),
            class_counts=dict(sorted(cast(defaultdict[str, int], row["class_counts"]).items())),
        )
        for step, row in sorted(rows.items())
    )


def _adaptive_sampling_event_steps(events: tuple[EventRecord, ...]) -> tuple[GRPOSamplingStep, ...]:
    rows: dict[int, dict[str, object]] = {}
    for event in events:
        if event.name != "adaptive_curriculum_allocation_selected":
            continue
        attributes = event.attributes
        step = attributes.get("step")
        task_ids = attributes.get("task_ids")
        if not isinstance(step, int) or isinstance(step, bool) or step < 0 or not isinstance(task_ids, list):
            continue
        valid_task_ids = [task_id for task_id in task_ids if isinstance(task_id, str)]
        row = rows.setdefault(
            step,
            {
                "task_ids": [],
                "new_tasks": 0,
                "discovery_reserved": 0,
                "discovery_fulfilled": 0,
                "duplicate_fallbacks": 0,
                "refill_rounds": 0,
                "class_counts": defaultdict(int),
            },
        )
        cast(list[str], row["task_ids"]).extend(valid_task_ids)
        for key in ("new_tasks_selected", "discovery_reserved", "discovery_fulfilled", "duplicate_fallbacks"):
            value = attributes.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                target = "new_tasks" if key == "new_tasks_selected" else key
                row[target] = cast(int, row[target]) + value
        round_index = attributes.get("round_index")
        if isinstance(round_index, int) and not isinstance(round_index, bool) and round_index >= 0:
            row["refill_rounds"] = max(cast(int, row["refill_rounds"]), round_index)
        class_counts = attributes.get("selected_classes")
        if isinstance(class_counts, Mapping):
            stored = cast(defaultdict[str, int], row["class_counts"])
            for class_id, count in class_counts.items():
                if isinstance(class_id, str) and isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                    stored[class_id] += count
    return tuple(
        GRPOSamplingStep(
            step=step,
            candidate_groups=len(task_ids),
            unique_tasks=len(set(task_ids)),
            new_tasks=cast(int, row["new_tasks"]),
            discovery_reserved=cast(int, row["discovery_reserved"]),
            discovery_fulfilled=cast(int, row["discovery_fulfilled"]),
            duplicate_fallbacks=cast(int, row["duplicate_fallbacks"]),
            refill_rounds=cast(int, row["refill_rounds"]),
            class_counts=dict(sorted(cast(defaultdict[str, int], row["class_counts"]).items())),
        )
        for step, row in sorted(rows.items())
        for task_ids in [cast(list[str], row["task_ids"])]
    )


def _threshold_fired(value: float, rule: HealthRuleDefinition) -> bool:
    if rule.threshold is None or rule.operator is None:
        raise ValueError(f"threshold rule {rule.id!r} is incomplete")
    return {
        "gt": value > rule.threshold,
        "gte": value >= rule.threshold,
        "lt": value < rule.threshold,
        "lte": value <= rule.threshold,
        "eq": value == rule.threshold,
    }[rule.operator]


def _cursor_payload(view: RunView) -> dict[str, JsonValue]:
    tips: dict[str, JsonValue] = {}
    for chart in view.charts:
        for series in chart.series:
            if series.points:
                point = series.points[-1]
                tips[series.name] = {"step": point.step, "value": point.value}
    return {
        "run_id": view.run.run_id,
        "status": view.run.status,
        "summary": {value.key: {"state": value.state, "value": value.value} for value in view.summary},
        "alerts": [alert.id for alert in view.alerts],
        "tips": tips,
    }


def _encode_cursor(payload: Mapping[str, JsonValue]) -> str:
    raw = json.dumps(dict(payload), sort_keys=True, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_cursor(cursor: str | None, run_id: str) -> dict[str, Any]:
    if cursor is None:
        return {"run_id": run_id, "status": None, "summary": {}, "alerts": [], "tips": {}}
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        value = json.loads(base64.urlsafe_b64decode(padded).decode())
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("run delta cursor is invalid") from error
    if not isinstance(value, dict) or value.get("run_id") != run_id:
        raise ValueError("run delta cursor does not belong to this run")
    for key, expected in (("summary", dict), ("alerts", list), ("tips", dict)):
        if not isinstance(value.get(key), expected):
            raise ValueError("run delta cursor payload is invalid")
    return value


def _downsample(series: MetricSeries, maximum: int) -> tuple[MetricSeries, bool]:
    points = series.points
    if len(points) <= maximum:
        return series, False
    bucket_count = max(1, maximum // 2)
    selected = []
    for index in range(bucket_count):
        start = index * len(points) // bucket_count
        end = max(start + 1, (index + 1) * len(points) // bucket_count)
        bucket = points[start:end]
        low = min(bucket, key=lambda point: point.value)
        high = max(bucket, key=lambda point: point.value)
        candidates = [low] if low == high else [low, high]
        selected.extend(sorted(candidates, key=lambda point: point.step if point.step is not None else -1))
    selected = selected[:maximum]
    # Preserve the terminal observation. Without this, a long campaign can
    # render a chart whose apparent latest point predates the actual run end.
    if points[-1] not in selected:
        selected[-1] = points[-1]
    selected.sort(key=lambda point: point.step if point.step is not None else -1)
    return MetricSeries(name=series.name, points=tuple(selected)), True


async def _read_metric_series(
    source: RunDataSource,
    run_id: str,
    names: tuple[str, ...],
    *,
    chunk_size: int = 16,
) -> tuple[MetricSeries, ...]:
    """Read a wide metric view through a small bounded fan-out.

    Doris must extract each requested JSON field. Splitting a wide telemetry
    definition avoids one expression-heavy query while keeping the fan-out
    below the provider's ordinary request concurrency.
    """

    chunks = tuple(names[index : index + chunk_size] for index in range(0, len(names), chunk_size))
    if not chunks:
        return ()
    pages = await asyncio.gather(*(source.metric_series(run_id, chunk) for chunk in chunks))
    return tuple(series for page in pages for series in page)


def _config_values(value: JsonValue, key: str) -> tuple[JsonValue, ...]:
    values: list[JsonValue] = []
    if isinstance(value, dict):
        for item_key, item_value in value.items():
            if item_key == key:
                values.append(item_value)
            values.extend(_config_values(item_value, key))
    elif isinstance(value, list):
        for item in value:
            values.extend(_config_values(item, key))
    return tuple(values)


def _metric_grain(metric: str) -> Literal["update", "collection"]:
    if metric in DERIVED_COLLECTION_METRICS:
        return "collection"
    entry = CATALOG_BY_METRIC.get(metric)
    return "collection" if entry is not None and entry.entity == "collection" else "update"


COLLECTION_START_METRICS = ("train/rl/collection_updates", "train/rl/reward_mean", "train/rl/rollouts_attempted")


def _collection_starts(by_name: Mapping[str, MetricSeries], names: Iterable[str]) -> tuple[int, ...]:
    """Each collection's first-update step, in order, when collections span several updates; else empty."""

    def steps(selected: Iterable[str]) -> set[int]:
        return {
            point.step
            for name in selected
            for point in by_name.get(name, MetricSeries(name=name)).points
            if point.step is not None
        }

    names = tuple(names)
    collections = steps(name for name in names if _metric_grain(name) == "collection")
    updates = steps(name for name in names if _metric_grain(name) == "update")
    return tuple(sorted(collections)) if collections and updates - collections else ()


def _collection_time(
    by_name: Mapping[str, MetricSeries], collection_steps: Sequence[int], *, finished: bool
) -> MetricSeries | None:
    """Each collection's wall time: the summed step time of its updates, at its first update's step.

    Without multi-update collections every update is its own collection, so collection time is step
    time. A collection still training (fewer recorded updates than planned) is left out so the last
    point never reads as a sudden speed-up.
    """

    step_time = by_name.get("train/step_time_seconds")
    if step_time is None or not step_time.points:
        return None
    timed = sorted((point for point in step_time.points if point.step is not None), key=lambda point: point.step or 0)
    if not collection_steps:
        return MetricSeries(name=COLLECTION_TIME_METRIC, points=tuple(timed))
    planned = {
        point.step: int(point.value)
        for point in by_name.get("train/rl/collection_updates", MetricSeries(name="train/rl/collection_updates")).points
        if point.step is not None and point.value >= 1
    }
    points: list[MetricPoint] = []
    for index, start in enumerate(collection_steps):
        end = collection_steps[index + 1] if index + 1 < len(collection_steps) else None
        members = [point for point in timed if (point.step or 0) >= start and (end is None or (point.step or 0) < end)]
        if not members:
            continue
        if end is None and not finished:
            expected = planned.get(start) or (start - collection_steps[index - 1] if index else None)
            if expected is None or len(members) < expected:
                continue
        points.append(
            MetricPoint(
                value=sum(point.value for point in members),
                step=start,
                observed_at=members[-1].observed_at,
            )
        )
    return MetricSeries(name=COLLECTION_TIME_METRIC, points=tuple(points))


def _chart_views(
    definitions: Sequence[ChartDefinition],
    by_name: Mapping[str, MetricSeries],
    presentation_by_name: Mapping[str, MetricSeries],
    collection_steps: Sequence[int] = (),
) -> tuple[ChartView, ...]:
    """Chart views, naming the series that are per collection when collections span updates.

    When a run trains on each sampled population with several updates, population
    (collection) metrics have one point per collection while optimizer metrics have
    one per update. Charts keep both; ``collection_series`` tells readers which values
    hold across the updates of their collection.
    """

    multi_update = bool(collection_steps)
    return tuple(
        ChartView(
            key=chart.key,
            title=chart.title,
            question=chart.question,
            series=tuple(presentation_by_name.get(name, MetricSeries(name=name)) for name in chart.metrics),
            collection_series=(
                tuple(name for name in chart.metrics if _metric_grain(name) == "collection") if multi_update else ()
            ),
        )
        for chart in definitions
        if any(by_name.get(name, MetricSeries(name=name)).points for name in chart.metrics)
    )


def _config_positive_int(resolved_inputs: Mapping[str, JsonValue], key: str) -> int | None:
    for value in _config_values(dict(resolved_inputs), key):
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def _condition_active(
    condition: EvidenceCondition,
    resolved_inputs: Mapping[str, JsonValue],
    series: Mapping[str, MetricSeries],
) -> bool:
    if condition == "validation_configured":
        return bool(_config_values(dict(resolved_inputs), "validation_dataset")) or bool(
            _config_values(dict(resolved_inputs), "validation_dataset_id")
        )
    if condition == "gradient_clipping_enabled":
        configured = _config_values(dict(resolved_inputs), "max_grad_norm")
        return any(isinstance(value, int | float) and value > 0 for value in configured) or bool(
            series.get("train/gradient_clipped", MetricSeries(name="train/gradient_clipped")).points
        )
    if condition == "source_scores_available":
        coverage = series.get(
            "train/data/preference_score_coverage",
            MetricSeries(name="train/data/preference_score_coverage"),
        )
        return bool(coverage.points and coverage.points[-1].value > 0)
    if condition == "distributed":
        return any(
            isinstance(value, int | float) and value > 1
            for value in _config_values(dict(resolved_inputs), "world_size")
        )
    if condition == "quantized_update":
        kinds = {str(value).lower() for value in _config_values(dict(resolved_inputs), "parameter_update_kind")}
        return bool(kinds & {"qlora", "quantization-aware"})
    if condition == "packing_enabled":
        return any(value is True for value in _config_values(dict(resolved_inputs), "packing"))
    if condition == "reference_kl_enabled":
        return any(
            isinstance(value, int | float) and not isinstance(value, bool) and value > 0
            for value in _config_values(dict(resolved_inputs), "beta")
        )
    if condition == "decoupled_rollout":
        return any(
            isinstance(value, str) and value.split("@", 1)[0].lower() == "vllm"
            for value in _config_values(dict(resolved_inputs), "backend")
        )
    if condition == "asynchronous_rollout":
        return any(
            isinstance(value, str) and value.lower() == "async"
            for value in _config_values(dict(resolved_inputs), "mode")
        )
    if condition == "mtp_rollout_enabled":
        # Every drafting method (MTP, DSpark, DFlash, ...) reports the same vLLM
        # speculative counters, so the condition covers any selected method.
        speculative = _config_values(dict(resolved_inputs), "speculative_config")
        selected = any(isinstance(value, Mapping) and str(value.get("method", "")).strip() for value in speculative)
        methods = _config_values(dict(resolved_inputs), "speculative_method")
        return selected or any(isinstance(value, str) and value.strip() for value in methods)
    if condition == "quantized_kv_cache":
        return any(
            isinstance(value, str) and value.lower().startswith("turboquant_")
            for value in _config_values(dict(resolved_inputs), "kv_cache_dtype")
        )
    if condition == "tool_environment":
        categories = _config_values(dict(resolved_inputs), "environment_category")
        return (
            any(bool(value) for value in _config_values(dict(resolved_inputs), "tools"))
            or any(value is True for value in _config_values(dict(resolved_inputs), "tool_environment"))
            or any(isinstance(value, str) and "tool" in value.lower().split("-") for value in categories)
        )
    if condition == "dapo_algorithm_enabled":
        return any(
            isinstance(value, str) and value.lower() == "dapo"
            for value in _config_values(dict(resolved_inputs), "algorithm")
        )
    if condition == "olmo3_algorithm_enabled":
        configured = any(
            isinstance(value, str) and value.lower() == "olmo3"
            for value in _config_values(dict(resolved_inputs), "algorithm")
        )
        return configured or any(
            series.get(metric, MetricSeries(name=metric)).points
            for metric in (
                "train/rl/active_sampling_generation_rounds",
                "train/rl/active_sampling_retained_fraction",
                "train/rl/active_sampling_generated_rows",
            )
        )
    if condition == "explicit_policy_updates":
        # The run selected an explicit policy-update schedule, or its engine
        # reported resolved applied updates.
        configured = any(value is not None for value in _config_values(dict(resolved_inputs), "policy_updates"))
        applied = series.get(
            "train/rl/applied_optimizer_updates", MetricSeries(name="train/rl/applied_optimizer_updates")
        )
        return configured or bool(applied.points)
    raise ValueError(f"unknown evidence condition: {condition}")


def _evidence_completeness(
    definition: JobTelemetryDefinition,
    resolved_inputs: Mapping[str, JsonValue],
    series: Mapping[str, MetricSeries],
    *,
    trace_count: int = 0,
) -> EvidenceCompleteness:
    requirements: list[EvidenceRequirement] = []
    if definition.evidence_requirements:
        for requirement in definition.evidence_requirements:
            active = requirement.level != "conditional" or _condition_active(
                cast(EvidenceCondition, requirement.condition), resolved_inputs, series
            )
            missing = tuple(
                metric for metric in requirement.metrics if not series.get(metric, MetricSeries(name=metric)).points
            )
            if not active:
                state = "not_applicable"
                condition_label = (
                    requirement.condition.replace("_", " ") if requirement.condition is not None else "not selected"
                )
                reason = f"Condition {condition_label} is not active."
                missing = ()
            elif missing:
                state = "missing"
                reason = f"Missing {', '.join(missing)}. {requirement.reason}"
            else:
                state = "available"
                reason = requirement.reason
            requirements.append(
                EvidenceRequirement(
                    key=requirement.key,
                    label=requirement.label,
                    level=requirement.level,
                    state=state,
                    metrics=requirement.metrics,
                    missing_metrics=missing,
                    reason=reason,
                )
            )
    else:
        for field in definition.summary_fields:
            if not field.required:
                continue
            available = bool(series.get(field.metric, MetricSeries(name=field.metric)).points)
            requirements.append(
                EvidenceRequirement(
                    key=field.key,
                    label=field.label,
                    level="required",
                    state="available" if available else "missing",
                    metrics=(field.metric,),
                    missing_metrics=() if available else (field.metric,),
                    reason="Required summary telemetry for this job view.",
                )
            )
    required = [item for item in requirements if item.level == "required"]
    conditional = [item for item in requirements if item.level == "conditional" and item.state != "not_applicable"]
    missing_required = any(item.state == "missing" for item in required)
    missing_conditional = any(item.state == "missing" for item in conditional)
    state = "insufficient" if missing_required else "partial" if missing_conditional else "complete"
    validation = next((item for item in requirements if item.key == "held_out_preferences"), None)
    if definition.job_kind in GROUP_POLICY_JOB_KINDS | {"train.sampo", "train.distill"}:
        research_ready = state == "complete" and trace_count > 0
    else:
        research_ready = state == "complete" and validation is not None and validation.state == "available"
    return EvidenceCompleteness(
        state=state,
        research_ready=research_ready,
        required_available=sum(item.state == "available" for item in required),
        required_total=len(required),
        conditional_available=sum(item.state == "available" for item in conditional),
        conditional_active=len(conditional),
        requirements=tuple(requirements),
    )


class ObservatoryService:
    """Single application service consumed by Python, HTTP, MCP, CLI, and UI."""

    def __init__(
        self,
        source: RunDataSource | Mapping[str, RunDataSource] | RunSourceRegistry,
        definitions: Mapping[str, JobTelemetryDefinition] = DEFAULT_TELEMETRY_DEFINITIONS,
        *,
        semantic_provider: SemanticSummaryProvider | None = None,
        redaction: RedactionPolicy | None = None,
        source_discovery: TrackioSourceDiscovery | None = None,
        architecture_loader: ArchitectureLoader | None = None,
        note_store_factory: NoteStoreFactory | None = None,
        note_templates: TemplateSet | None = None,
        note_writes: bool = False,
        default_source_id: str | None = None,
    ) -> None:
        # Requests without a source read this one; never "whichever source sorts first",
        # which with discovered Trackio projects is an unrelated project.
        self._default_source_id = default_source_id
        if isinstance(source, RunSourceRegistry):
            self.registry = source
        else:
            sources = {"default": source} if not isinstance(source, Mapping) else dict(source)
            self.registry = RunSourceRegistry(cast(Mapping[str, RunDataSource], sources))
        self._definitions = dict(definitions)
        self._redaction = redaction or RedactionPolicy()
        self._semantic = SemanticAnalysisService(semantic_provider)
        self._source_discovery = source_discovery
        # Reads model configs for the settings calculator; None keeps reviews to rule findings.
        self._architecture_loader = architecture_loader
        self._trace_read_contexts: dict[tuple[str, str], _TraceReadContext] = {}
        # (expires at, summaries newest first, live, last full read at)
        self._trace_summary_cache: dict[tuple[str, str], tuple[float, tuple[TraceSummary, ...], bool, float]] = {}
        self._trace_summary_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._rollout_behavior_cache: dict[tuple[str, str], tuple[float, RolloutBehaviorView]] = {}
        self._rollout_behavior_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._prompt_group_reward_cache: dict[tuple[str, str], tuple[float, PromptGroupRewardView]] = {}
        self._prompt_group_reward_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._rollout_time_cache: dict[
            tuple[str, str], tuple[float, RolloutTimeView, dict[int | None, TraceAggregateBucket] | None]
        ] = {}
        self._rollout_time_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._evaluation_cache: dict[str, tuple[float, EvaluationIndex]] = {}
        self.notes = RunNotes(
            self, store_factory=note_store_factory, templates=note_templates or TemplateSet(), writes=note_writes
        )

    def resolve_source_id(self, requested: str | None = None) -> str:
        """The source a request reads: the one it names, else the configured default,
        else the only source. With several sources and no default, a request must name one."""

        available = self.registry.source_ids
        if not available:
            raise LookupError("Observatory has no configured sources")
        listing = ", ".join(available)
        if requested:
            if requested not in available:
                raise LookupError(f"Observatory source {requested!r} is not configured (sources: {listing})")
            return requested
        if self._default_source_id is not None:
            if self._default_source_id not in available:
                raise LookupError(
                    f"the default Observatory source {self._default_source_id!r} is not available "
                    f"(sources: {listing}); pass source_id"
                )
            return self._default_source_id
        if len(available) == 1:
            return available[0]
        raise LookupError(f"Observatory reads {len(available)} sources ({listing}); pass source_id")

    def _locator(self, value: str | RunLocator) -> RunLocator:
        if isinstance(value, RunLocator):
            return value
        return RunLocator(source_id=self.resolve_source_id(), run_id=value)

    def _remember_trace_read_context(
        self,
        locator: RunLocator,
        detail: RunDetail,
    ) -> _TraceReadContext:
        definition = self._definitions.get(detail.summary.job_kind)
        trace_type = (
            definition.trace_sections[0].trace_type
            if definition is not None and definition.trace_sections
            else "verifiers"
        )
        context = _TraceReadContext(
            detail=detail,
            trace_type=trace_type,
            expires_at=time.monotonic() + (60.0 if detail.summary.status == "running" else 300.0),
        )
        key = (locator.source_id, locator.run_id)
        self._trace_read_contexts[key] = context
        if len(self._trace_read_contexts) > 512:
            self._trace_read_contexts.pop(next(iter(self._trace_read_contexts)))
        return context

    async def _trace_read_context(self, locator: RunLocator) -> _TraceReadContext:
        key = (locator.source_id, locator.run_id)
        cached = self._trace_read_contexts.get(key)
        if cached is not None and cached.expires_at > time.monotonic():
            return cached
        source = self.registry.resolve(locator)
        detail = await source.get_run(locator.run_id)
        return self._remember_trace_read_context(locator, detail)

    async def start_source_discovery(self) -> None:
        if self._source_discovery is not None:
            await self._source_discovery.start()

    async def stop_source_discovery(self) -> None:
        if self._source_discovery is not None:
            await self._source_discovery.stop()

    async def refresh_sources(self) -> SourceRefreshStatus:
        if self._source_discovery is None:
            return SourceRefreshStatus(enabled=False, state="disabled")
        return await self._source_discovery.refresh()

    def source_refresh_status(self) -> SourceRefreshStatus:
        if self._source_discovery is None:
            return SourceRefreshStatus(enabled=False, state="disabled")
        return self._source_discovery.status()

    def get_job_telemetry_schema(self, job_kind: str) -> JobTelemetryDefinition:
        try:
            return self._definitions[job_kind]
        except KeyError as error:
            available = ", ".join(sorted(self._definitions)) or "none"
            raise KeyError(f"job telemetry is not defined for {job_kind!r}; available: {available}") from error

    def list_job_kinds(self) -> tuple[JobTelemetryDefinition, ...]:
        return tuple(self._definitions[key] for key in sorted(self._definitions))

    async def list_sources(self) -> tuple[SourceSummary, ...]:
        return await self.registry.sources()

    async def list_runs(
        self,
        query: RunQuery | None = None,
        *,
        source_id: str | None = None,
    ) -> tuple[LocatedRunSummary, ...]:
        return await self.registry.list_runs(query or RunQuery(), source_id=source_id)

    async def get_run(self, locator: RunLocator) -> LocatedRunSummary:
        return await self.registry.get_run(locator)

    async def locate_run(self, run_id: str) -> tuple[LocatedRunSummary, ...]:
        return await self.registry.locate_run(run_id)

    async def get_run_view(
        self,
        run: str | RunLocator,
        mode: ViewMode = "auto",
        metrics: tuple[str, ...] = (),
    ) -> RunView:
        """Compatibility Python view for registered metric schemas.

        New consumers should use ``get_run_view_response`` to receive strict
        job-evaluation and generic variants.
        """
        locator = self._locator(run)
        detail = await self.registry.resolve(locator).get_run(locator.run_id)
        self._remember_trace_read_context(locator, detail)
        definition = self.get_job_telemetry_schema(detail.summary.job_kind)
        if mode == "generic":
            raise ValueError("use get_run_view_response for generic mode")
        return await self._metric_job_view(locator, definition, detail=detail)

    async def get_run_view_response(
        self,
        run: str | RunLocator,
        mode: ViewMode = "auto",
        metrics: tuple[str, ...] = (),
    ) -> RunViewResponse:
        locator = self._locator(run)
        source = self.registry.resolve(locator)
        detail = await source.get_run(locator.run_id)
        self._remember_trace_read_context(locator, detail)
        definition = self._definitions.get(detail.summary.job_kind)
        if mode == "job" and definition is None:
            raise LookupError(f"job view is unavailable for {detail.summary.job_kind!r}")
        if mode == "generic" or definition is None:
            generic = await self._generic_view(locator, metrics, detail=detail)
            reason = None if mode == "generic" else f"No job view is registered for {detail.summary.job_kind}."
            return RunViewResponse(
                requested_mode=mode,
                resolved_mode="generic",
                fallback_reason=reason,
                view=generic,
            )
        if detail.summary.job_kind == "serve.benchmark":
            serving = await project_serving_benchmark(locator, source, detail, self._redaction)
            view: RunView | EvaluationRunView | ServingBenchmarkRunView = serving.model_copy(
                update={
                    "configuration": await configuration_review(
                        self._redaction.mapping(detail.resolved_inputs), self._architecture_loader
                    )
                }
            )
        else:
            metric_view = await self._metric_job_view(locator, definition, detail=detail)
            if detail.summary.job_kind.startswith("eval."):
                evaluation = await trace_evaluation_view(
                    source,
                    locator.run_id,
                    expected=_evaluation_expected_traces(
                        metric_view.resolved_inputs,
                        fallback=detail.trace_count or None,
                    ),
                    metadata=_evaluation_metadata(metric_view.resolved_inputs),
                )
                view = EvaluationRunView(
                    schema_version=metric_view.schema_version,
                    locator=locator,
                    run=metric_view.run,
                    summary=metric_view.summary,
                    charts=metric_view.charts,
                    metric_help=metric_view.metric_help,
                    completeness=metric_view.completeness,
                    alerts=metric_view.alerts,
                    evaluation=evaluation,
                    comparison_key=_evaluation_population_key(metric_view),
                    artifacts=metric_view.artifacts,
                    execution_targets=metric_view.execution_targets,
                    resolved_inputs=metric_view.resolved_inputs,
                    configuration=metric_view.configuration,
                    source_metadata=metric_view.source_metadata,
                    trace_evaluation_enabled=metric_view.trace_evaluation_enabled,
                    capabilities=metric_view.capabilities,
                )
            else:
                view = metric_view
        return RunViewResponse(requested_mode=mode, resolved_mode="job", view=view)

    async def _metric_job_view(
        self,
        locator: RunLocator,
        definition: JobTelemetryDefinition,
        *,
        detail: RunDetail | None = None,
    ) -> RunView:
        source = self.registry.resolve(locator)
        if detail is None:
            detail = await source.get_run(locator.run_id)
        names = tuple(sorted(definition.metric_names - DERIVED_COLLECTION_METRICS))
        series_values, artifacts = await asyncio.gather(
            _read_metric_series(source, locator.run_id, names), source.artifacts(locator.run_id)
        )
        by_name = {series.name: series for series in series_values}
        collection_steps = _collection_starts(by_name, names)
        if COLLECTION_TIME_METRIC in definition.metric_names:
            collection_time = _collection_time(by_name, collection_steps, finished=detail.summary.status != "running")
            if collection_time is not None:
                by_name[COLLECTION_TIME_METRIC] = collection_time
        presentation_by_name = {
            name: _presentation_metric_series(_downsample(series, 400)[0]) for name, series in by_name.items()
        }
        summary = tuple(
            SummaryValue(
                key=field.key,
                label=field.label,
                metric=field.metric,
                state=(
                    "available"
                    if (
                        value := _reduce(
                            by_name.get(field.metric, MetricSeries(name=field.metric)), field.reducer, field.window
                        )
                    )
                    is not None
                    else "missing"
                ),
                value=value,
                unit=field.unit,
                window=field.window,
            )
            for field in definition.summary_fields
        )
        charts = _chart_views(definition.charts, by_name, presentation_by_name, collection_steps)
        completeness = _evidence_completeness(
            definition,
            detail.resolved_inputs,
            by_name,
            trace_count=detail.trace_count,
        )
        execution_targets = execution_target_contexts(detail.resolved_inputs)
        resolved_inputs = self._redaction.mapping(detail.resolved_inputs)
        configuration = await configuration_review(resolved_inputs, self._architecture_loader, series_values)
        return RunView(
            schema_version=definition.schema_version,
            locator=locator,
            run=detail.summary,
            summary=summary,
            charts=charts,
            collection_steps=collection_steps,
            metric_help=definition.metric_help,
            completeness=completeness,
            grpo=(
                _grpo_projection(detail.resolved_inputs, by_name, detail.events)
                if definition.job_kind in GROUP_POLICY_JOB_KINDS | {"train.sampo"}
                else None
            ),
            alerts=self._alerts(
                detail.summary.status,
                definition,
                summary,
                by_name,
                completeness,
                trace_count=detail.trace_count,
            ),
            artifacts=artifacts,
            execution_targets=execution_targets,
            resolved_inputs=resolved_inputs,
            configuration=configuration,
            source_metadata=self._redaction.mapping(detail.source_metadata),
            trace_count=detail.trace_count,
            trace_evaluation_enabled=bool(definition.trace_sections),
            capabilities=source.capabilities,
        )

    async def _generic_view(
        self,
        locator: RunLocator,
        metrics: tuple[str, ...],
        *,
        detail: RunDetail | None = None,
    ) -> GenericRunView:
        source = self.registry.resolve(locator)
        if detail is None:
            detail, artifacts = await asyncio.gather(source.get_run(locator.run_id), source.artifacts(locator.run_id))
        else:
            artifacts = await source.artifacts(locator.run_id)
        catalog = self._catalog(detail.metric_names)
        selected = None
        if metrics:
            selected = await self.get_metric_series(locator, MetricSeriesQuery(names=metrics))
        events = tuple(
            EventRecord(
                name=event.name,
                occurred_at=event.occurred_at,
                attributes=self._redaction.mapping(event.attributes),
            )
            for event in detail.events
        )
        resolved_inputs = self._redaction.mapping(detail.resolved_inputs)
        return GenericRunView(
            locator=locator,
            run=detail.summary,
            metric_catalog=catalog,
            selected_series=selected,
            events=events,
            artifacts=artifacts,
            execution_targets=execution_target_contexts(detail.resolved_inputs),
            resolved_inputs=resolved_inputs,
            configuration=await configuration_review(resolved_inputs, self._architecture_loader),
            source_metadata=self._redaction.mapping(detail.source_metadata),
            trace_count=detail.trace_count,
            trace_evaluation_enabled=detail.trace_count > 0,
            capabilities=source.capabilities,
        )

    @staticmethod
    def _catalog(names: tuple[str, ...]) -> MetricCatalog:
        grouped: dict[str, list[str]] = defaultdict(list)
        for name in sorted(set(names)):
            grouped[name.split("/", 1)[0]].append(name)
        return MetricCatalog(
            namespaces=tuple(
                MetricNamespace(name=namespace, metrics=tuple(values)) for namespace, values in sorted(grouped.items())
            ),
            total=sum(len(values) for values in grouped.values()),
        )

    async def list_run_metrics(self, run: str | RunLocator) -> MetricCatalog:
        locator = self._locator(run)
        detail = await self.registry.resolve(locator).get_run(locator.run_id)
        return self._catalog(detail.metric_names)

    async def get_system_metrics(self, run: str | RunLocator) -> SystemMetricsView:
        """Return the same canonical runtime evidence for every job kind."""

        locator = self._locator(run)
        source = self.registry.resolve(locator)
        detail = await source.get_run(locator.run_id)
        cards = (
            (
                "gpu_utilization",
                "GPU utilization",
                "system/gpu_utilization",
                "%",
                "Share of the sampling interval during which the accelerator was executing work.",
                "Sustained high utilization usually means the accelerator is being kept busy; low values should be correlated with data loading, communication, and step-time evidence.",
                "A device average can hide imbalance between ranks.",
            ),
            (
                "gpu_memory",
                "GPU memory",
                "system/gpu_vram_used_bytes",
                "bytes",
                "Accelerator memory currently occupied by the training process.",
                "Approaching device capacity increases out-of-memory risk and may constrain batch or sequence length.",
                "Allocated, reserved, and device-wide memory are different measures; this card shows the recorded provider series.",
            ),
            (
                "cpu_utilization",
                "CPU utilization",
                "system/cpu_percent",
                "%",
                "CPU capacity used by the training process or host during the sampling interval.",
                "High CPU use paired with low GPU use can indicate input preparation or orchestration bottlenecks.",
                "Provider definitions may report one-core or whole-host percentages.",
            ),
            (
                "process_memory",
                "Process memory",
                "system/process_rss_bytes",
                "bytes",
                "Resident host memory occupied by the training process.",
                "A steadily rising value can indicate caching pressure or a memory leak.",
                None,
            ),
            (
                "wall_time",
                "Wall time",
                "system/wall_time_s",
                "s",
                "Elapsed wall-clock time since the run started.",
                "Use it to align runtime events and estimate time-to-completion from comparable runs.",
                None,
            ),
            (
                "traces_dropped",
                "Dropped traces",
                "tracking/traces_dropped",
                "traces",
                "Trace records the observer could not persist or synchronize.",
                "Zero is expected; any non-zero value means trace-backed evidence is incomplete.",
                "Metric series and artifacts may still be complete even when traces were dropped.",
            ),
        )
        requested = tuple(
            sorted(
                {
                    *(
                        name
                        for name in detail.metric_names
                        if name.startswith(("system/", "tracking/", "serve/backend/"))
                    ),
                    *(
                        name
                        for name in (
                            "train/rl/rollout_tokens_per_second",
                            "train/rl/time/rollout_seconds",
                        )
                        if name in detail.metric_names
                    ),
                    *(metric for _, _, metric, *_ in cards),
                }
            )
        )
        series_values = await _read_metric_series(source, locator.run_id, requested)
        by_name = {series.name: series for series in series_values}
        presentation_by_name = {
            name: _presentation_metric_series(_downsample(series, 400)[0]) for name, series in by_name.items()
        }
        sample_count = max(
            (len(series.points) for name, series in by_name.items() if name.startswith("system/")),
            default=0,
        )
        summary = tuple(
            SystemMetricSummary(
                key=key,
                label=label,
                metric=metric,
                value=(values.points[-1].value if (values := by_name.get(metric)) and values.points else None),
                unit=unit,
                state="available" if metric in by_name and by_name[metric].points else "missing",
                description=description,
                interpretation=interpretation,
                caveat=caveat,
            )
            for key, label, metric, unit, description, interpretation, caveat in cards
        )
        groups = []
        for key, title, names in (
            (
                "compute",
                "Compute utilization",
                ("system/gpu_utilization", "system/cpu_percent"),
            ),
            (
                "memory",
                "Memory pressure",
                ("system/gpu_vram_used_bytes", "system/process_rss_bytes"),
            ),
            (
                "runtime",
                "Runtime and observer health",
                ("system/wall_time_s", "tracking/traces_written", "tracking/traces_dropped"),
            ),
            (
                "inference_backend",
                "Inference backend pressure",
                (
                    "serve/backend/kv_cache_usage_ratio",
                    "serve/backend/running_requests",
                    "serve/backend/waiting_requests",
                ),
            ),
        ):
            group_series = tuple(presentation_by_name[name] for name in names if name in presentation_by_name)
            if group_series:
                groups.append(SystemMetricGroup(key=key, title=title, series=group_series))
        execution_targets = execution_target_contexts(detail.resolved_inputs)
        capacity_state, capacity_bytes = execution_target_capacity(execution_targets)
        phase_projection = project_runtime_phases(detail, by_name)
        kv_usage = by_name.get("serve/backend/kv_cache_usage_ratio")
        kv_peak_series = by_name.get("serve/backend/kv_cache_peak_usage_ratio")
        kv_capacity = _reduce(
            by_name.get(
                "serve/backend/kv_cache_capacity_tokens",
                MetricSeries(name="serve/backend/kv_cache_capacity_tokens"),
            ),
            "last",
        )
        kv_peak = _reduce(
            kv_peak_series or MetricSeries(name="serve/backend/kv_cache_peak_usage_ratio"),
            "max",
        )
        if kv_peak is None and kv_usage is not None:
            kv_peak = _reduce(kv_usage, "max")
        mtp_acceptance = by_name.get("serve/backend/speculative_acceptance_rate")
        mtp_length = by_name.get("serve/backend/speculative_accepted_length")
        rollout_throughput = by_name.get("train/rl/rollout_tokens_per_second")
        rollout_seconds = by_name.get("train/rl/time/rollout_seconds")
        mtp_selected = _condition_active("mtp_rollout_enabled", detail.resolved_inputs, by_name)
        environment_concurrency = _config_positive_int(detail.resolved_inputs, "max_concurrent")
        inference_sequence_cap = _config_positive_int(detail.resolved_inputs, "max_num_seqs")
        rollouts_per_prompt = _config_positive_int(detail.resolved_inputs, "num_generations")
        # Rollouts in one collection (sampled population): prompt groups times attempts per prompt,
        # else veRL's global batch. One collection may feed several optimizer updates.
        prompts_per_collection = _config_positive_int(detail.resolved_inputs, "num_prompts_per_step")
        rollouts_per_collection = (
            prompts_per_collection * rollouts_per_prompt
            if prompts_per_collection is not None and rollouts_per_prompt is not None
            else _config_positive_int(detail.resolved_inputs, "global_batch_size")
        )
        backend_runtime = (
            BackendRuntimeSummary(
                kv_cache_capacity_tokens=kv_capacity,
                kv_cache_peak_usage_ratio=kv_peak,
                kv_cache_samples=max(
                    len(kv_usage.points) if kv_usage is not None else 0,
                    len(kv_peak_series.points) if kv_peak_series is not None else 0,
                ),
                mtp_selected=mtp_selected,
                mtp_acceptance_rate=_reduce(
                    mtp_acceptance or MetricSeries(name="serve/backend/speculative_acceptance_rate"),
                    "last",
                ),
                mtp_accepted_length=_reduce(
                    mtp_length or MetricSeries(name="serve/backend/speculative_accepted_length"),
                    "last",
                ),
                mtp_samples=max(
                    len(mtp_acceptance.points) if mtp_acceptance is not None else 0,
                    len(mtp_length.points) if mtp_length is not None else 0,
                ),
                rollout_tokens_per_second_latest=_reduce(
                    rollout_throughput or MetricSeries(name="train/rl/rollout_tokens_per_second"),
                    "last",
                ),
                rollout_tokens_per_second_mean=_reduce(
                    rollout_throughput or MetricSeries(name="train/rl/rollout_tokens_per_second"),
                    "mean",
                ),
                rollout_seconds_latest=_reduce(
                    rollout_seconds or MetricSeries(name="train/rl/time/rollout_seconds"),
                    "last",
                ),
                rollout_seconds_mean=_reduce(
                    rollout_seconds or MetricSeries(name="train/rl/time/rollout_seconds"),
                    "mean",
                ),
                rollout_samples=max(
                    len(rollout_throughput.points) if rollout_throughput is not None else 0,
                    len(rollout_seconds.points) if rollout_seconds is not None else 0,
                ),
                environment_concurrency=environment_concurrency,
                inference_sequence_cap=inference_sequence_cap,
                rollouts_per_prompt=rollouts_per_prompt,
                rollouts_per_collection=rollouts_per_collection,
            )
            if any(
                value is not None
                for value in (
                    kv_capacity,
                    kv_peak,
                    mtp_acceptance,
                    mtp_length,
                    rollout_throughput,
                    rollout_seconds,
                    environment_concurrency,
                    inference_sequence_cap,
                    rollouts_per_prompt,
                    rollouts_per_collection,
                )
            )
            or mtp_selected
            else None
        )
        inference_timing = (
            await _inference_timing_summary(source, locator.run_id)
            if detail.summary.job_kind == "serve.benchmark" and detail.trace_count
            else None
        )
        return SystemMetricsView(
            locator=locator,
            state="available" if sample_count else "unavailable",
            window_started_at=detail.summary.started_at,
            window_finished_at=detail.summary.finished_at,
            sample_count=sample_count,
            summary=summary,
            groups=tuple(groups),
            missing=tuple(item.metric for item in summary if item.state == "missing"),
            phase_state=phase_projection.state,
            phase_intervals=phase_projection.intervals,
            phase_segments=phase_projection.segments,
            phase_summary=phase_projection.summary,
            phase_issues=phase_projection.issues,
            unclassified_sample_count=phase_projection.unclassified_sample_count,
            execution_targets=execution_targets,
            vram_capacity_state=capacity_state,
            vram_capacity_bytes=capacity_bytes,
            vram_observed_peak_bytes=phase_projection.vram_observed_peak_bytes,
            inference_timing=inference_timing,
            backend_runtime=backend_runtime,
            capabilities=source.capabilities,
        )

    async def get_metric_series(self, run: str | RunLocator, query: MetricSeriesQuery) -> MetricSeriesSet:
        locator = self._locator(run)
        source = self.registry.resolve(locator)
        detail = await source.get_run(locator.run_id)
        unknown = set(query.names) - set(detail.metric_names)
        if unknown:
            raise ValueError(f"unknown metric names: {', '.join(sorted(unknown))}")
        raw = await source.metric_series(
            locator.run_id,
            query.names,
            start_step=query.start_step,
            end_step=query.end_step,
            page_size=min(max(query.max_points * 2, 100), 2000),
        )
        filtered = []
        requested = 0
        changed = False
        for series in raw:
            points = tuple(
                point
                for point in series.points
                if (query.start_step is None or point.step is None or point.step >= query.start_step)
                and (query.end_step is None or point.step is None or point.step <= query.end_step)
            )
            requested += len(points)
            value, downsampled = _downsample(MetricSeries(name=series.name, points=points), query.max_points)
            filtered.append(value)
            changed = changed or downsampled
        return MetricSeriesSet(
            series=tuple(filtered),
            downsampled=changed,
            requested_points=requested,
            returned_points=sum(len(series.points) for series in filtered),
        )

    async def get_run_alerts(self, run: str | RunLocator) -> tuple[RunAlert, ...]:
        view = (await self.get_run_view_response(run)).view
        return view.alerts if not isinstance(view, GenericRunView) else ()

    async def get_run_delta(self, run: str | RunLocator, cursor: str | None = None) -> RunDelta:
        locator = self._locator(run)
        view = (await self.get_run_view_response(locator)).view
        if not isinstance(view, RunView):
            return RunDelta(
                run_id=locator.run_id,
                status=view.run.status,
                changed_summary=(),
                alerts_added=(),
                alerts_removed=(),
                series_tips=(),
                cursor=_encode_cursor({"run_id": locator.run_id, "summary": {}, "alerts": [], "tips": {}}),
            )
        definition = self.get_job_telemetry_schema(view.run.job_kind)
        previous = _decode_cursor(cursor, locator.run_id)
        current = _cursor_payload(view)
        changes = []
        for value in view.summary:
            old = previous["summary"].get(value.key)
            if old != {"state": value.state, "value": value.value}:
                changes.append(
                    SummaryChange(
                        key=value.key,
                        previous=old.get("value") if isinstance(old, dict) else None,
                        current=value.value,
                        state=value.state,
                    )
                )
        previous_alerts = {str(value) for value in previous["alerts"]}
        current_alerts = {alert.id: alert for alert in view.alerts}
        tips: dict[str, SeriesTip] = {}
        for chart in view.charts:
            for series in chart.series:
                if series.name not in definition.delta_tip_metrics or not series.points:
                    continue
                point = series.points[-1]
                if previous["tips"].get(series.name) != {"step": point.step, "value": point.value}:
                    tips[series.name] = SeriesTip(metric=series.name, step=point.step, value=point.value)
        return RunDelta(
            run_id=locator.run_id,
            status=view.run.status,
            changed_summary=tuple(changes),
            alerts_added=tuple(current_alerts[key] for key in sorted(set(current_alerts) - previous_alerts)),
            alerts_removed=tuple(sorted(previous_alerts - set(current_alerts))),
            series_tips=tuple(tips[name] for name in definition.delta_tip_metrics if name in tips)[:5],
            cursor=_encode_cursor(current),
        )

    async def compare_runs(self, runs: tuple[str | RunLocator, ...]) -> RunComparison:
        if not runs:
            return RunComparison(state="incomparable", columns=(), rows=(), reason="no runs were supplied")
        locators = tuple(self._locator(run) for run in runs)
        responses = await asyncio.gather(*(self.get_run_view_response(locator, mode="job") for locator in locators))
        views = tuple(response.view for response in responses)
        if any(not isinstance(view, RunView | EvaluationRunView) for view in views):
            return RunComparison(state="incomparable", columns=(), rows=(), reason="a job view is unavailable")
        job_views = cast(tuple[RunView | EvaluationRunView, ...], views)
        job_kinds = {view.run.job_kind for view in job_views}
        versions = {view.schema_version for view in job_views}
        if len(job_kinds) != 1 or len(versions) != 1:
            return RunComparison(
                state="incomparable",
                columns=(),
                rows=(),
                reason="runs use different job kinds or view schema versions",
            )
        evaluation_views = tuple(view for view in job_views if isinstance(view, EvaluationRunView))
        if evaluation_views and len(evaluation_views) != len(job_views):
            return RunComparison(
                state="incomparable",
                columns=(),
                rows=(),
                reason="evaluation runs cannot be compared with non-evaluation job views",
            )
        basis: tuple[str, ...] = ()
        if evaluation_views:
            identities = {_evaluation_population_key(view) for view in evaluation_views}
            if len(identities) != 1:
                return RunComparison(
                    job_kind=next(iter(job_kinds)),
                    state="incomparable",
                    columns=(),
                    rows=(),
                    reason=(
                        "runs use different evaluation populations; dataset/task identity, split, seed, "
                        "environment source, and native metric schema must match"
                    ),
                    basis=(
                        "job kind",
                        "dataset/task selection",
                        "split/subset/seed",
                        "environment source",
                        "native metric schema",
                    ),
                )
            basis = (
                "job kind",
                "dataset/task selection",
                "split/subset/seed",
                "environment source",
                "native metric schema",
            )
        job_kind = next(iter(job_kinds))
        definition = self.get_job_telemetry_schema(job_kind)
        rows = []
        for locator, view in zip(locators, job_views, strict=True):
            values = {value.key: value for value in view.summary}
            rows.append(
                ComparisonRow(
                    locator=locator,
                    run_id=view.run.run_id,
                    values={key: values[key].value for key in definition.comparison_keys},
                    states={key: values[key].state for key in definition.comparison_keys},
                    context=(
                        _comparison_context(view)
                        if isinstance(view, EvaluationRunView)
                        else _training_comparison_context(view)
                    ),
                )
            )
        return RunComparison(
            job_kind=job_kind,
            state="comparable",
            columns=definition.comparison_keys,
            rows=tuple(rows),
            basis=basis or ("job kind",),
            differences=() if evaluation_views else _training_differences([row.context for row in rows]),
        )

    async def get_trace_evaluation_view(
        self,
        run: str | RunLocator,
        *,
        include_traces: bool = True,
    ) -> TraceEvaluationView:
        locator = self._locator(run)
        source = self.registry.resolve(locator)
        context = await self._trace_read_context(locator)
        detail = context.detail
        return await trace_evaluation_view(
            source,
            locator.run_id,
            expected=_evaluation_expected_traces(
                detail.resolved_inputs,
                fallback=detail.trace_count or None,
            ),
            trace_type=context.trace_type,
            metadata=_evaluation_metadata(detail.resolved_inputs),
            include_traces=include_traces,
        )

    async def get_rollout_behavior_view(self, run: str | RunLocator) -> RolloutBehaviorView:
        """Return persisted per-optimizer-step rollout facts when available.

        The projection deliberately uses the provider-neutral aggregate only:
        a provider without trace facts produces an explicit unavailable view,
        rather than reopening native trace payloads. Cache the bounded
        aggregate and coalesce concurrent requests so a browser refresh never
        repeats the provider read for the same run.
        """

        locator = self._locator(run)
        key = (locator.source_id, locator.run_id)
        cached = self._rollout_behavior_cache.get(key)
        if cached is not None and cached[0] > time.monotonic():
            return cached[1]
        lock = self._rollout_behavior_locks.setdefault(key, asyncio.Lock())
        async with lock:
            cached = self._rollout_behavior_cache.get(key)
            if cached is not None and cached[0] > time.monotonic():
                return cached[1]
            source = self.registry.resolve(locator)
            context = await self._trace_read_context(locator)
            detail = context.detail
            view = await rollout_behavior_view(
                source,
                locator.run_id,
                expected=_evaluation_expected_traces(
                    detail.resolved_inputs,
                    fallback=detail.trace_count or None,
                ),
                trace_type=context.trace_type,
            )
            # Active routed pages poll once a minute. Terminal evidence is
            # stable enough to avoid re-reading every full trace on tab flips.
            ttl = 60.0 if view.live or detail.summary.status == "running" else 300.0
            self._rollout_behavior_cache[key] = (time.monotonic() + ttl, view)
            if len(self._rollout_behavior_cache) > 512:
                self._rollout_behavior_cache.pop(next(iter(self._rollout_behavior_cache)))
            return view

    async def get_trace_summary_page(
        self,
        run: str | RunLocator,
        *,
        cursor: str | None = None,
        limit: int = 100,
        step: int | None = None,
        slice_key: str | None = None,
        outcome: TraceOutcome | None = None,
        search: str | None = None,
    ) -> TraceSummaryPage:
        locator = self._locator(run)
        source = self.registry.resolve(locator)
        context = await self._trace_read_context(locator)
        detail = context.detail
        if step is not None or slice_key or outcome or (search and search.strip()):
            summaries, live = await self._trace_filter_population(locator, context)
            page = filtered_trace_summary_page(
                summaries,
                cursor=cursor,
                limit=limit,
                step=step,
                slice_key=slice_key,
                outcome=outcome,
                search=search,
                live=live,
            )
            return page.model_copy(update={"items": await _with_fact_counts(source, page.items)})
        page = await trace_summary_page(
            source,
            locator.run_id,
            total=detail.trace_count,
            cursor=cursor,
            limit=limit,
            trace_type=context.trace_type,
            newest_first=detail.summary.job_kind.startswith("train."),
            metadata=(
                _evaluation_metadata(detail.resolved_inputs) if detail.summary.job_kind.startswith("eval.") else None
            ),
        )
        return page.model_copy(update={"items": await _with_fact_counts(source, page.items)})

    async def get_trace_filter_options(self, run: str | RunLocator) -> TraceFilterOptions:
        locator = self._locator(run)
        context = await self._trace_read_context(locator)
        summaries, _ = await self._trace_filter_population(locator, context)
        options = trace_filter_options(summaries)
        # A rollout's step is its collection's first update; number collections when they span updates.
        source = self.registry.resolve(locator)
        names = tuple(
            name
            for name in (*COLLECTION_START_METRICS, "train/step_time_seconds")
            if name in context.detail.metric_names
        )
        series = {item.name: item for item in await source.metric_series(locator.run_id, names)} if names else {}
        return options.model_copy(update={"collection_steps": _collection_starts(series, names)})

    async def get_rollout_time(self, run: str | RunLocator) -> RolloutTimeView:
        """Per-step rollout phase time; finished steps are reused across refreshes."""

        locator = self._locator(run)
        key = (locator.source_id, locator.run_id)
        cached = self._rollout_time_cache.get(key)
        if cached is not None and cached[0] > time.monotonic():
            return cached[1]
        lock = self._rollout_time_locks.setdefault(key, asyncio.Lock())
        async with lock:
            cached = self._rollout_time_cache.get(key)
            if cached is not None and cached[0] > time.monotonic():
                return cached[1]
            context = await self._trace_read_context(locator)
            live = context.detail.summary.status == "running"
            source = self.registry.resolve(locator)
            aggregate_payload: PayloadAggregate | None = getattr(source, "aggregate_trace_payload", None)
            buckets = (
                await refresh_rollout_time_buckets(
                    locator.run_id,
                    context.trace_type,
                    cached[2] if cached is not None else None,
                    aggregate_payload=aggregate_payload,
                    aggregate_facts=getattr(source, "aggregate_trace_facts", None),
                )
                if callable(aggregate_payload)
                else None
            )
            view = rollout_time_view(buckets, live=live)
            self._rollout_time_cache[key] = (time.monotonic() + (20.0 if live else 600.0), view, buckets)
            if len(self._rollout_time_cache) > 64:
                self._rollout_time_cache.pop(next(iter(self._rollout_time_cache)))
            return view

    async def get_prompt_group_rewards(self, run: str | RunLocator) -> PromptGroupRewardView:
        locator = self._locator(run)
        key = (locator.source_id, locator.run_id)
        cached = self._prompt_group_reward_cache.get(key)
        if cached is not None and cached[0] > time.monotonic():
            return cached[1]
        lock = self._prompt_group_reward_locks.setdefault(key, asyncio.Lock())
        async with lock:
            cached = self._prompt_group_reward_cache.get(key)
            if cached is not None and cached[0] > time.monotonic():
                return cached[1]
            context = await self._trace_read_context(locator)
            detail = context.detail
            if detail.summary.job_kind not in GROUP_POLICY_JOB_KINDS | {"train.sampo"}:
                raise ValueError("prompt-group rewards are only available for group-policy and SAMPO runs")
            result = await self.registry.resolve(locator).aggregate_trace_facts(
                locator.run_id,
                TraceFactsQuery(
                    trace_type=context.trace_type,
                    group_by=("prompt_group_id", "task_id", "rollout_step"),
                    aggregates=(
                        TraceFactAggregate(measure="task_reward", operation="sum"),
                        TraceFactAggregate(measure="task_reward", operation="sum_squares"),
                    ),
                ),
            )
            view = prompt_group_reward_view(
                result,
                expected_size=_config_positive_int(detail.resolved_inputs, "num_generations"),
                recorded_traces=detail.trace_count,
                live=detail.summary.status == "running",
            )
            self._prompt_group_reward_cache[key] = (time.monotonic() + (15.0 if view.live else 300.0), view)
            if len(self._prompt_group_reward_cache) > 512:
                self._prompt_group_reward_cache.pop(next(iter(self._prompt_group_reward_cache)))
            return view

    async def _trace_filter_population(
        self,
        locator: RunLocator,
        context: _TraceReadContext,
    ) -> tuple[tuple[TraceSummary, ...], bool]:
        """Every summary of a run, for exact run-wide filters.

        A finished run's population is read once and kept. A live run's cache is
        refreshed after 15 seconds by reading only the traces newer than it holds,
        with a full re-read every 10 minutes; before, every refresh re-read the
        whole run (minutes for a large RL run, whose payloads Trackio reads whole).
        """

        key = (locator.source_id, locator.run_id)
        cached = self._trace_summary_cache.get(key)
        now = time.monotonic()
        if cached is not None and cached[0] > now:
            return cached[1], cached[2]
        lock = self._trace_summary_locks.setdefault(key, asyncio.Lock())
        async with lock:
            cached = self._trace_summary_cache.get(key)
            now = time.monotonic()
            if cached is not None and cached[0] > now:
                return cached[1], cached[2]
            detail = context.detail
            source = self.registry.resolve(locator)
            running = detail.summary.status == "running"
            newest_first = detail.summary.job_kind.startswith("train.")
            metadata = (
                _evaluation_metadata(detail.resolved_inputs) if detail.summary.job_kind.startswith("eval.") else None
            )
            if cached is not None and newest_first and now - cached[3] < 600.0:
                newer, live = await newer_trace_summaries(
                    source,
                    locator.run_id,
                    trace_type=context.trace_type,
                    metadata=metadata,
                    known=frozenset(item.external_id for item in cached[1]),
                )
                summaries, full_at = (*newer, *cached[1]), cached[3]
            else:
                summaries, live = await trace_summary_population(
                    source,
                    locator.run_id,
                    trace_type=context.trace_type,
                    newest_first=newest_first,
                    metadata=metadata,
                )
                full_at = now
            # Freshness counts from when the read finished: a full read of a large run takes longer
            # than the live refresh interval.
            self._trace_summary_cache.pop(key, None)
            self._trace_summary_cache[key] = (
                time.monotonic() + (15.0 if running else 3600.0),
                summaries,
                live,
                full_at,
            )
            if len(self._trace_summary_cache) > 4:
                self._trace_summary_cache.pop(next(iter(self._trace_summary_cache)))
            return summaries, live

    async def get_run_comparison_key(self, run: str | RunLocator) -> tuple[str, str] | None:
        """Return the lightweight population key used to populate Compare."""

        locator = self._locator(run)
        source = self.registry.resolve(locator)
        detail = await source.get_run(locator.run_id)
        definition = self._definitions.get(detail.summary.job_kind)
        if definition is None or not detail.summary.job_kind.startswith("eval."):
            return None
        metric_view = await self._metric_job_view(locator, definition)
        return detail.summary.job_kind, _evaluation_population_key(metric_view)

    async def get_trace_detail(self, run: str | RunLocator, trace_id: str) -> TraceDetail:
        locator = self._locator(run)
        source = self.registry.resolve(locator)
        run_detail = (await self._trace_read_context(locator)).detail
        metadata = (
            _evaluation_metadata(run_detail.resolved_inputs)
            if run_detail.summary.job_kind.startswith("eval.")
            else None
        )
        return await load_trace_detail(
            source,
            locator.run_id,
            trace_id,
            self._redaction,
            metadata=metadata,
        )

    async def get_work_package_view(
        self,
        work_package_id: str,
        *,
        project_id: str | None = None,
        source_id: str | None = None,
    ) -> WorkPackageView:
        return await self.registry.work_package_view(
            work_package_id,
            project_id=project_id,
            source_id=source_id,
        )

    async def get_serving_capacity_view(
        self,
        work_package_id: str,
        *,
        project_id: str | None = None,
        source_id: str | None = None,
    ) -> ServingCapacityWorkPackageView:
        located = await self.registry.list_runs(
            RunQuery(
                project_id=project_id,
                work_package_id=work_package_id,
                job_kinds=("serve.benchmark",),
                limit=1000,
            )
        )
        if source_id is not None:
            self.registry.resolve(RunLocator(source_id=source_id, run_id="source-probe"))
            located = tuple(item for item in located if item.locator.source_id == source_id)

        async def project(item: LocatedRunSummary) -> ServingBenchmarkRunView:
            source = self.registry.resolve(item.locator)
            detail = await source.get_run(item.locator.run_id)
            return await project_serving_benchmark(
                item.locator,
                source,
                detail,
                self._redaction,
                include_request_traces=detail.trace_count > 0,
                include_artifacts=False,
            )

        views = await asyncio.gather(*(project(item) for item in located))
        strict_candidates = [
            (item, view)
            for item, view in zip(located, views, strict=True)
            if len(view.operating_points) > 1
            and view.population.cohort == "representative"
            and view.eligibility.requirements_digest is not None
            and view.execution_target_id is not None
            and view.workload_id is not None
            and view.population.corpus_digest is not None
        ]
        reference = strict_candidates[0] if strict_candidates else None
        reference_view = reference[1] if reference is not None else None

        contenders: list[ServingContenderView] = []
        for item, view in zip(located, views, strict=True):
            mismatch: list[str] = []
            if reference_view is None:
                mismatch.append("no decision-grade multi-point representative sweep is available")
            else:
                comparisons = (
                    (
                        "requirements",
                        view.eligibility.requirements_digest,
                        reference_view.eligibility.requirements_digest,
                    ),
                    ("execution target", view.execution_target_id, reference_view.execution_target_id),
                    ("workload", view.workload_id, reference_view.workload_id),
                    (
                        "corpus",
                        view.population.corpus_digest,
                        reference_view.population.corpus_digest,
                    ),
                    (
                        "calculator",
                        view.eligibility.calculator_version,
                        reference_view.eligibility.calculator_version,
                    ),
                    ("cohort", view.population.cohort, "representative"),
                )
                mismatch.extend(
                    label for label, actual, expected in comparisons if actual is None or actual != expected
                )
                if len(view.operating_points) < 2:
                    mismatch.append("run contains only one operating point")
            contenders.append(
                ServingContenderView(
                    locator=item.locator,
                    run_key=item.run_key,
                    display_name=item.run.display_name,
                    started_at=item.run.started_at,
                    model_variant_id=view.model_variant_id,
                    inference_binding_id=view.inference_binding_id,
                    inference_backend=view.inference_backend,
                    workload_id=view.workload_id,
                    corpus_digest=view.population.corpus_digest,
                    execution_target_id=view.execution_target_id,
                    requirements_digest=view.eligibility.requirements_digest,
                    calculator_version=view.eligibility.calculator_version,
                    comparable=not mismatch,
                    comparability_reason=(
                        None if not mismatch else "Incomparable: " + ", ".join(dict.fromkeys(mismatch)) + "."
                    ),
                    selected_point=view.selected_point,
                    eligibility=view.eligibility,
                )
            )

        pareto_candidates = [
            contender
            for contender in contenders
            if contender.comparable
            and contender.eligibility.state == "eligible"
            and contender.selected_point is not None
            and contender.selected_point.aggregate_output_tps is not None
            and contender.selected_point.p95_ttft_ms is not None
            and contender.selected_point.peak_vram_bytes is not None
        ]

        def dominates(left: ServingContenderView, right: ServingContenderView) -> bool:
            left_point = cast(Any, left.selected_point)
            right_point = cast(Any, right.selected_point)
            no_worse = (
                left_point.aggregate_output_tps >= right_point.aggregate_output_tps
                and left_point.p95_ttft_ms <= right_point.p95_ttft_ms
                and left_point.peak_vram_bytes <= right_point.peak_vram_bytes
            )
            strictly_better = (
                left_point.aggregate_output_tps > right_point.aggregate_output_tps
                or left_point.p95_ttft_ms < right_point.p95_ttft_ms
                or left_point.peak_vram_bytes < right_point.peak_vram_bytes
            )
            return no_worse and strictly_better

        pareto_keys = {
            contender.run_key
            for contender in pareto_candidates
            if not any(
                other.run_key != contender.run_key and dominates(other, contender) for other in pareto_candidates
            )
        }
        contenders = [
            contender.model_copy(update={"pareto_member": contender.run_key in pareto_keys}) for contender in contenders
        ]
        pareto = tuple(
            ServingParetoPoint(
                run_key=contender.run_key,
                model_variant_id=contender.model_variant_id,
                inference_binding_id=contender.inference_binding_id,
                aggregate_output_tps=cast(float, contender.selected_point.aggregate_output_tps),
                p95_ttft_ms=cast(float, contender.selected_point.p95_ttft_ms),
                peak_vram_bytes=int(cast(float, contender.selected_point.peak_vram_bytes)),
            )
            for contender in contenders
            if contender.pareto_member and contender.selected_point is not None
        )
        rows = []
        for item, view in zip(located, views, strict=True):
            for point in view.operating_points:
                rows.append(
                    ServingCapacityRunRow(
                        locator=item.locator,
                        run_key=item.run_key,
                        display_name=item.run.display_name,
                        started_at=item.run.started_at,
                        model_variant_id=view.model_variant_id,
                        inference_binding_id=view.inference_binding_id,
                        inference_backend=view.inference_backend,
                        workload_id=view.workload_id,
                        execution_target_id=view.execution_target_id,
                        requirements_digest=view.eligibility.requirements_digest,
                        point=point,
                        point_state=(
                            "incomplete"
                            if point.evidence_state != "complete"
                            else "valid"
                            if point.valid
                            else "constraint_failed"
                        ),
                        point_label=(
                            f"{point.terminal_status.replace('_', ' ').title()} boundary"
                            if point.terminal_status is not None
                            else "Incomplete evidence"
                            if point.evidence_state != "complete"
                            else "Valid point"
                            if point.valid
                            else "Constraint missed"
                        ),
                        eligibility=view.eligibility,
                    )
                )
        rows.sort(
            key=lambda row: (
                row.inference_binding_id or "",
                row.point.concurrency,
                row.started_at,
            )
        )
        projects = {item.run.project_id for item in located}
        return ServingCapacityWorkPackageView(
            project_id=project_id or (next(iter(projects)) if len(projects) == 1 else None),
            work_package_id=work_package_id,
            methodology="strict_pareto" if reference_view is not None else "cross_run_compatibility",
            explanation=(
                "Comparable contenders use the same representative workload, corpus, project requirements, "
                "execution target, and calculator. Ineligible and incomparable runs remain visible."
                if reference_view is not None
                else "Compatibility projection across historical single-point runs. "
                "Rows are grouped by inference binding and are not treated as one decision-grade sweep."
            ),
            requirements=reference_view.requirements if reference_view is not None else (),
            execution_target_id=reference_view.execution_target_id if reference_view is not None else None,
            workload_id=reference_view.workload_id if reference_view is not None else None,
            corpus_digest=reference_view.population.corpus_digest if reference_view is not None else None,
            requirements_digest=(
                reference_view.eligibility.requirements_digest if reference_view is not None else None
            ),
            calculator_version=(reference_view.eligibility.calculator_version if reference_view is not None else None),
            contenders=tuple(contenders),
            pareto=pareto,
            rows=tuple(rows),
        )

    async def describe_semantics(self, *, job_kinds: tuple[str, ...] = ()) -> SemanticDescription:
        """The semantic tables, dimensions, measures and metrics, optionally for some job kinds."""
        from .semantic_layer import FRAMEWORK_MODEL, describe_semantics

        return describe_semantics(FRAMEWORK_MODEL, job_kinds=job_kinds)

    async def query_semantics(self, query: SemanticQuery | SqlQuery, *, source_id: str | None = None) -> SemanticResult:
        """Answer the short form or read-only SQL inside the source's storage (Trackio project SQL)."""
        from .semantic_layer import FRAMEWORK_MODEL, run_semantic_query, run_sql_query

        source = self.registry.resolve(RunLocator(source_id=self.resolve_source_id(source_id), run_id="semantic-query"))
        if isinstance(query, SqlQuery):
            return await run_sql_query(FRAMEWORK_MODEL, source, query)
        return await run_semantic_query(FRAMEWORK_MODEL, source, query)

    async def evaluations(self, *, source_id: str | None = None) -> EvaluationIndex:
        """Every evaluation run with the model and checkpoint it scored; cached for a minute."""
        source = self.resolve_source_id(source_id)
        cached = self._evaluation_cache.get(source)
        if cached is not None and cached[0] > time.monotonic():
            return cached[1]
        index = await evaluation_index(source, lambda query: self.query_semantics(query, source_id=source))
        self._evaluation_cache[source] = (time.monotonic() + 60.0, index)
        return index

    async def evaluation_task_scores(self, runs: Sequence[RunLocator]) -> EvaluationTaskScores:
        """Per-task scores of evaluation runs from one source."""
        sources = {locator.source_id for locator in runs}
        if len(sources) > 1:
            raise ValueError("evaluation task scores read one source at a time")
        if not sources:
            return EvaluationTaskScores(source_id=self.resolve_source_id())
        source = sources.pop()
        return await evaluation_tasks(
            source,
            [locator.run_id for locator in runs],
            lambda query: self.query_semantics(query, source_id=source),
        )

    async def run_card(self, run: str | RunLocator) -> RenderedNote:
        """The job kind's note template rendered for this run."""
        return await self.notes.card(self._locator(run))

    async def render_note(self, run: str | RunLocator, body_md: str) -> RenderedNote:
        """Render note Markdown for a run without saving it."""
        return await self.notes.render(self._locator(run), body_md)

    async def run_notes(self, run: str | RunLocator, *, kind: str | None = None) -> tuple[RenderedRunNote, ...]:
        return await self.notes.notes(self._locator(run), kind=kind)

    async def run_note_history(self, run: str | RunLocator, note_id: str) -> tuple[RunNote, ...]:
        return await self.notes.history(self._locator(run), note_id)

    async def add_run_note(self, run: str | RunLocator, request: NoteAddRequest, *, source: NoteSource) -> RunNote:
        return await self.notes.add(self._locator(run), request, source)

    async def revise_run_note(
        self, run: str | RunLocator, note_id: str, request: NoteReviseRequest, *, source: NoteSource
    ) -> RunNote:
        return await self.notes.revise(self._locator(run), note_id, request, source)

    async def delete_run_note(
        self, run: str | RunLocator, note_id: str, request: NoteDeleteRequest, *, source: NoteSource
    ) -> RunNote:
        return await self.notes.delete(self._locator(run), note_id, request, source)

    async def summarize_run(self, run: str | RunLocator, request: SemanticSummaryRequest) -> SemanticSummaryResult:
        response = await self.get_run_view_response(
            run,
            mode="generic" if request.scope == "metrics" else "auto",
            metrics=request.metric_names,
        )
        return await self._semantic.summarize(response, request)

    @staticmethod
    def _alerts(
        status: str,
        definition: JobTelemetryDefinition,
        summary: tuple[SummaryValue, ...],
        series: Mapping[str, MetricSeries],
        completeness: EvidenceCompleteness,
        *,
        trace_count: int = 0,
    ) -> tuple[RunAlert, ...]:
        alerts: list[RunAlert] = []
        if status == "failed":
            alerts.append(RunAlert(id="run-failed", severity="error", message="The run failed."))
        elif status in {"partial", "cancelled", "unsupported"}:
            alerts.append(
                RunAlert(id=f"run-{status}", severity="warning", message=f"The run finished with status {status}.")
            )
        if definition.job_kind in GROUP_POLICY_JOB_KINDS | {"train.sampo", "train.distill"} and trace_count == 0:
            technique = definition.job_kind.removeprefix("train.")
            alerts.append(
                RunAlert(
                    id=f"missing-{technique}-traces",
                    severity="error",
                    message=(
                        f"{definition.display_name} rollout traces are missing, "
                        "so aggregate training evidence cannot be audited."
                    ),
                    field="traces",
                )
            )
        by_key = {value.key: value for value in summary}
        for field in definition.summary_fields:
            if field.required and by_key[field.key].state == "missing":
                alerts.append(
                    RunAlert(
                        id=f"missing-{field.key}",
                        severity="warning",
                        message=f"Required telemetry is missing: {field.label}.",
                        field=field.key,
                    )
                )
        for requirement in completeness.requirements:
            if requirement.state != "missing" or requirement.level == "diagnostic":
                continue
            alerts.append(
                RunAlert(
                    id=f"evidence-{requirement.key}",
                    severity="error" if requirement.level == "required" else "warning",
                    message=f"{requirement.label} evidence is incomplete.",
                    field=requirement.key,
                )
            )
        for rule in definition.health_rules:
            values = [point.value for point in series.get(rule.metric, MetricSeries(name=rule.metric)).points]
            fired = (
                any(not math.isfinite(value) for value in values)
                if rule.kind == "non_finite"
                else bool(values and _threshold_fired(values[-1], rule))
            )
            if fired:
                alerts.append(RunAlert(id=rule.id, severity=rule.severity, message=rule.message, field=rule.metric))
        return tuple(sorted(alerts, key=lambda alert: alert.id))


RunViewService = ObservatoryService

__all__ = ["ObservatoryService", "RunViewService"]
