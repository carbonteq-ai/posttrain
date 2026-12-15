"""Public endpoint-neutral evaluation operation."""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from posttrain.common import LocalArtifactRef, ProducedArtifact, RunContext

from .backends.verifiers import VerifiersRunResult, inventory_verifiers_tasks, run_verifiers
from .requests import EvaluateRequest, RemoteEvaluationBinding, RemotePolicy
from .results import EvaluationResult, TraceSynchronization, evaluation_status
from .selection import resolve_evaluation_selection

type EvaluationContext = RunContext
type EvaluationRunner = Callable[[EvaluationContext, EvaluateRequest, Path], VerifiersRunResult]


def _sync_error_class(error: str) -> str:
    candidate = error.partition(":")[0].strip()
    return candidate if candidate.isidentifier() else "UnknownError"


def _directory_digest(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(item for item in path.rglob("*") if item.is_file()):
        digest.update(child.relative_to(path).as_posix().encode())
        digest.update(b"\0")
        with child.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _compress_traces(output_dir: Path) -> None:
    """Replace the native ``traces.jsonl`` with a deterministic gzip copy before publication.

    Verifiers repeats each assessment batch's source and view blocks in every lifecycle
    batch, so a 100-episode multi-turn tool-use evaluation reaches about 1.2 GB of highly
    repetitive JSON (about 21x smaller as gzip). The trace synchronizer has already read the
    plain file when this runs; readers open ``traces.jsonl.gz`` with ``gzip.open``.
    """

    source = output_dir / "traces.jsonl"
    if not source.is_file():
        return
    target = output_dir / "traces.jsonl.gz"
    partial = target.with_name(target.name + ".partial")
    with source.open("rb") as plain, partial.open("wb") as raw:
        with gzip.GzipFile(filename="traces.jsonl", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as packed:
            shutil.copyfileobj(plain, packed, 8 * 1024 * 1024)
    partial.replace(target)
    source.unlink()


def evaluate(
    context: EvaluationContext,
    request: EvaluateRequest,
    *,
    runner: EvaluationRunner = run_verifiers,
) -> EvaluationResult:
    """Evaluate one model/environment cell and retain its native result bundle."""

    selection = request.plan.selection_for(request.environment_id)
    if request.manifest is None and selection is not None:
        request = replace(
            request,
            manifest=resolve_evaluation_selection(
                inventory_verifiers_tasks(request.environment),
                selection,
            ),
        )

    environment = request.environment
    num_tasks, num_rollouts, max_concurrent = request.resolved_budget
    attributes = _attributes(request)
    attributes.update(
        {
            "environment_id": environment.id,
            "environment_category": environment.category,
            "reasoning_mode": request.resolved_reasoning_mode,
            "num_tasks": num_tasks,
            "num_rollouts": num_rollouts,
            "max_concurrent": max_concurrent,
            "task_selection": (
                "resolved-manifest"
                if request.manifest is not None
                else "verifiers-fixed-shuffle"
                if request.resolved_shuffle
                else "head"
            ),
        }
    )
    if request.manifest is not None:
        attributes.update(
            {
                "evaluation_manifest_digest": request.manifest.digest,
                "evaluation_inventory_digest": request.manifest.inventory_digest,
                "evaluation_eligible_tasks": request.manifest.eligible_count,
                "evaluation_selected_tasks": len(request.manifest.tasks),
                "evaluation_selection_shortfall": request.manifest.shortfall,
            }
        )
    context.event("evaluation_started", attributes)
    output_dir = context.workspace / "evaluation" / environment.id
    output_dir.mkdir(parents=True, exist_ok=False)
    if request.manifest is not None:
        (output_dir / "evaluation-manifest.json").write_text(
            json.dumps(request.manifest.to_payload(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    backend = runner(context, request, output_dir)
    _compress_traces(output_dir)
    artifact = ProducedArtifact(
        name=f"evaluation/{_model_id(request)}/{_plan_id(request)}/{environment.id}",
        kind="verifiers-evaluation",
        reference=LocalArtifactRef(output_dir, _directory_digest(output_dir)),
        metadata={
            **attributes,
            "environment_package": environment.source.package,
            "environment_revision": environment.revision,
        },
        role="evaluation",
    )
    context.artifact(artifact)
    sync = TraceSynchronization(
        observed=backend.synchronization.observed_records,
        emitted=backend.synchronization.emitted_records,
        invalid=backend.synchronization.invalid_records,
        failed_batches=backend.synchronization.failed_batches,
        unsynchronized=backend.synchronization.unsynchronized_records,
        errors=tuple(backend.synchronization.errors),
    )
    trace_schema_mismatch = any("unsupported trace fact dimension" in error for error in sync.errors)
    context.metrics(
        {
            "eval/run/rollouts_attempted": backend.population.attempted,
            "eval/run/rollouts_complete": backend.population.complete,
            "eval/run/rollouts_failed": backend.population.failed,
            "eval/run/rollouts_truncated": backend.population.truncated,
            "eval/run/coverage_missing": backend.population.coverage_missing,
            "eval/run/model_call_error_rollouts": backend.population.model_call_error_rollouts,
            "eval/run/model_call_http_400_rollouts": backend.population.model_call_http_400_rollouts,
            "eval/run/context_overflow_rollouts": backend.population.context_overflow_rollouts,
            "eval/traces_observed": sync.observed,
            "eval/traces_emitted": sync.emitted,
            "eval/trace_records_invalid": sync.invalid,
            "eval/trace_sync_failed_batches": sync.failed_batches,
            "eval/traces_unsynchronized": sync.unsynchronized,
            "eval/trace_sync_complete": int(sync.complete),
            "eval/trace_sync_schema_mismatch": int(trace_schema_mismatch),
        },
        attributes=attributes,
    )
    status = evaluation_status(backend.population, synchronized=sync.complete)
    if not sync.complete:
        context.event(
            "evaluation_trace_sync_failed",
            {
                **attributes,
                "failed_batches": sync.failed_batches,
                "unsynchronized_records": sync.unsynchronized,
                "schema_mismatch": trace_schema_mismatch,
                "error_classes": ", ".join(sorted({_sync_error_class(error) for error in sync.errors})),
                "native_artifact_retained": True,
            },
        )
    context.event(
        "evaluation_completed",
        {
            **attributes,
            "rollouts": backend.population.attempted,
            "rollouts_complete": backend.population.complete,
            "rollouts_failed": backend.population.failed,
            "rollouts_truncated": backend.population.truncated,
            "coverage_missing": backend.population.coverage_missing,
            "model_call_error_rollouts": backend.population.model_call_error_rollouts,
            "model_call_http_400_rollouts": backend.population.model_call_http_400_rollouts,
            "context_overflow_rollouts": backend.population.context_overflow_rollouts,
            "trace_sync_complete": sync.complete,
            "evaluation_status": status,
        },
    )
    if status == "failed":
        # Evidence above is retained; the run fails because nothing was measured.
        raise RuntimeError(
            f"all {backend.population.attempted} evaluation rollouts failed execution; "
            "see the errors recorded on their traces"
        )
    return EvaluationResult(
        plan_id=_plan_id(request),
        environment_id=environment.id,
        model_id=_model_id(request),
        trace_ids=backend.trace_ids,
        native_artifact=artifact,
        synchronization=sync,
        population=backend.population,
    )


def general(
    context: EvaluationContext,
    request: EvaluateRequest,
    *,
    runner: EvaluationRunner = run_verifiers,
) -> EvaluationResult:
    """Run one cell from a general evaluation plan."""

    if request.plan.kind != "general":
        raise ValueError("eval.general requires a general evaluation plan")
    return evaluate(context, request, runner=runner)


def domain(
    context: EvaluationContext,
    request: EvaluateRequest,
    *,
    runner: EvaluationRunner = run_verifiers,
) -> EvaluationResult:
    """Run one cell from a domain evaluation plan."""

    if request.plan.kind != "domain":
        raise ValueError("eval.domain requires a domain evaluation plan")
    return evaluate(context, request, runner=runner)


def _attributes(request: EvaluateRequest) -> dict[str, str | int]:
    measurement = request.plan.measurement_for(request.environment_id)
    attributes: dict[str, str | int] = {
        "evaluation_subject_id": request.model.id,
        "evaluation_plan_id": request.plan.id,
        "evaluation_plan_kind": request.plan.kind,
        "inference_binding_id": request.inference.id,
        "execution_target_id": request.target.id,
        "evaluation_estimator": measurement.estimator,
        "evaluation_missing_policy": measurement.missing,
    }
    if isinstance(request.model, RemotePolicy):
        assert isinstance(request.inference, RemoteEvaluationBinding)
        attributes.update(
            {
                "evaluation_subject_kind": "remote-policy",
                "remote_policy_revision": request.model.revision,
                "remote_service_id": request.inference.service.id,
                "remote_service_revision": request.inference.service.revision,
                "remote_service_protocol": request.inference.service.protocol,
                "remote_service_origin": request.inference.service.origin,
            }
        )
    else:
        attributes["evaluation_subject_kind"] = "model-variant"
        attributes["model_variant_id"] = request.model.id
    return attributes


def _model_id(request: EvaluateRequest) -> str:
    return request.model.id


def _plan_id(request: EvaluateRequest) -> str:
    return request.plan.id


__all__ = ["EvaluationContext", "EvaluationRunner", "domain", "evaluate", "general"]
