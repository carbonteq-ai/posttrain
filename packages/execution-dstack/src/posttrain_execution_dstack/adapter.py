"""Thin dstack lifecycle adapter over an isolated Python-SDK bridge."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
import re
import shlex
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast
from urllib.parse import urlsplit

from posttrain.execution import (
    ExecutionHandle,
    ExecutionLogStream,
    ExecutionPlan,
    ExecutionRecord,
    ExecutionRequest,
    ExecutionResult,
    ExecutionState,
    LogCursor,
    LogPage,
    ProviderCleanupDeferred,
    ProviderCleanupResult,
    RuntimeImageRef,
)

TRUST_BUNDLE_CONTAINER_PATH = Path("/opt/posttrain/trust/ca-certificates.crt")
# Online-RL environments and vLLM open many short-lived sockets/files while a
# large rollout population is in flight. Keep this as a provider-side launch
# guard rather than relying on the worker image's inherited shell limit.
POSTTRAIN_NOFILE_LIMIT = 65536
# The job image merges this with the authorities it already trusts. Setting
# SSL_CERT_FILE here instead would replace that set rather than extend it,
# leaving an internally-trusting job unable to verify anything public.
_EXTRA_TRUST_VARIABLE = "POSTTRAIN_EXTRA_CA_BUNDLE"
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_HOSTNAME = re.compile(r"^(?=.{1,253}$)[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?$")
_MANAGED_RUN_STORAGE_ROOT = Path("/opt/posttrain/run")
_INTERRUPTION_RECOVERY_SECONDS = 2 * 60 * 60
_MAX_INTERRUPTION_RECOVERIES = 5

_STATE: dict[str, ExecutionState] = {
    "pending": "queued",
    "submitted": "queued",
    "provisioning": "starting",
    "running": "running",
    # dstack enters TERMINATING after both successful commands and explicit
    # stops. It is not terminal; wait for DONE, FAILED, or TERMINATED.
    "terminating": "running",
    "terminated": "cancelled",
    "failed": "failed",
    "done": "succeeded",
}


class DstackGateway(Protocol):
    def invoke(self, action: str, payload: Mapping[str, Any]) -> Mapping[str, Any]: ...


class DstackSdkBridge:
    """Call dstack's Python SDK in its Pydantic-1-compatible environment."""

    def __init__(
        self,
        python: Path,
        bridge: Path | None = None,
        *,
        environment_file: Path | None = None,
        runtime_environment: Mapping[str, str] | None = None,
        runtime_secret_references: Mapping[str, str] | None = None,
    ) -> None:
        # Preserve a virtualenv's ``bin/python`` symlink: resolving it escapes
        # the environment and loses the dstack installation.
        self._python = python.absolute()
        self._bridge = (bridge or Path(__file__).with_name("sdk_bridge.py")).resolve()
        self._environment_file = environment_file.resolve() if environment_file else None
        # The SDK process may need ambient or provider-credential values to
        # authenticate to dstack. Job values are deliberately a separate map:
        # they cross the bridge only for names declared by the execution
        # request, never by reading the submitting shell.
        self._runtime_environment = dict(runtime_environment or {})
        self._runtime_secret_references = dict(runtime_secret_references or {})
        if not self._python.is_file():
            raise FileNotFoundError(self._python)
        if not self._bridge.is_file():
            raise FileNotFoundError(self._bridge)
        if self._environment_file is not None and not self._environment_file.is_file():
            raise FileNotFoundError(self._environment_file)

    def _environment(self) -> dict[str, str]:
        environment = dict(os.environ)
        if self._environment_file is not None:
            for raw_line in self._environment_file.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                name, separator, raw_value = line.partition("=")
                if not separator or not name.strip():
                    raise RuntimeError("invalid dstack bridge environment file")
                parsed = shlex.split(raw_value, comments=False, posix=True)
                if len(parsed) != 1:
                    raise RuntimeError("invalid dstack bridge environment value")
                environment[name.strip()] = parsed[0]
        return environment

    def invoke(self, action: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        bridge_payload = dict(payload)
        environment = self._environment()
        configuration = payload.get("configuration")
        if configuration is not None:
            if not isinstance(configuration, Mapping):
                raise RuntimeError("dstack SDK bridge configuration is invalid")
            bridge_configuration = dict(configuration)
            # This private field is added immediately before the isolated bridge
            # process. It is intentionally absent from plans, submission receipts,
            # and gateway-visible configuration so no public representation can
            # accidentally serialize a secret value.
            runtime = dict(self._runtime_environment)
            references = dict(self._runtime_secret_references)
            if bridge_configuration.get("tags", {}).get("posttrain_ephemeral_nebius") == "true":
                # The project that owns the disposable worker also owns its
                # write token. Never transmit the submitter's Trackio token,
                # even on controller reattachment or a direct SDK submission.
                runtime.pop("TRACKIO_WRITE_TOKEN", None)
                environment.pop("TRACKIO_WRITE_TOKEN", None)
                references["TRACKIO_WRITE_TOKEN"] = "TRACKIO_WRITE_TOKEN"
            bridge_configuration["_posttrain_runtime_env"] = runtime
            bridge_configuration["_posttrain_runtime_secret_refs"] = references
            bridge_payload["configuration"] = bridge_configuration
        result = subprocess.run(
            [str(self._python), str(self._bridge), action],
            input=json.dumps(bridge_payload, separators=(",", ":"), sort_keys=True),
            text=True,
            capture_output=True,
            check=False,
            env=environment,
        )
        if result.returncode != 0:
            error_lines = [line.strip() for line in result.stderr.splitlines() if line.strip()]
            detail = " | ".join(error_lines[-8:])[:1500] if error_lines else "no diagnostic was returned"
            raise RuntimeError(f"dstack SDK bridge {action} failed with exit code {result.returncode}: {detail}")
        value = json.loads(result.stdout)
        if not isinstance(value, dict):
            raise RuntimeError("dstack SDK bridge returned a non-object response")
        return cast(dict[str, Any], value)


def _run_name(key: str) -> str:
    return f"pt-{hashlib.sha256(key.encode()).hexdigest()[:24]}"


def _cleanup_name(provider_id: str, run_id: str) -> str:
    identity = f"{provider_id}\0{run_id}\0workspace-cleanup-v2"
    return f"pt-clean-{hashlib.sha256(identity.encode()).hexdigest()[:18]}"


def _sequence(value: Any) -> list[Any] | None:
    if isinstance(value, Sequence) and not isinstance(value, str):
        return list(value)
    return None


def _integer(value: Any, default: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return default
    return int(value)


def _nebius_spot(request: ExecutionRequest) -> bool:
    """Validate the isolated, disposable, one-GPU placement before contacting dstack."""

    placement = request.target.placement
    backends = _sequence(placement.get("backends")) or []
    if (
        not request.target.id.startswith("targets/nebius-")
        and not any(str(b).strip().lower() == "nebius" for b in backends)
        and str(placement.get("backends")).strip().lower() != "nebius"
    ):
        return False
    if backends != ["nebius"] or placement.get("spot_policy") != "spot":
        raise ValueError("Nebius requires an exclusive spot backend")
    registry, separator, _ = request.image.value.partition("/")
    hostname = (urlsplit("//" + registry).hostname or "").rstrip(".")
    try:
        public = ipaddress.ip_address(hostname).is_global
    except ValueError:
        public = "." in hostname and not hostname.endswith((".lan", ".local", ".localhost", ".internal"))
    if not separator or not public or "@" in registry:
        raise ValueError("Nebius requires a cloud-accessible registry for the job image")
    if any(placement.get(k) for k in ("managed_run_storage", "fleets", "instances")):
        raise ValueError("Nebius spot requires a disposable task without worker or volume selectors")
    price = placement.get("max_price")
    if isinstance(price, bool) or not isinstance(price, int | float) or not 0 < price <= 2:
        raise ValueError("Nebius spot requires a positive max_price at most USD 2 per GPU hour")
    if any(type(placement.get(k, 1)) is not int or placement.get(k, 1) != 1 for k in ("gpu_count", "world_size")):
        raise ValueError("Nebius spot requires one GPU on one machine")
    disk = placement.get("disk_gb")
    if type(disk) is not int or disk < 160:
        raise ValueError("Nebius spot requires at least 160 GB of ephemeral disk")
    names = _sequence(placement.get("gpu_names")) or []
    expected = {"H200": 141, "RTXPRO6000": 96}
    if len(names) != 1 or not isinstance(names[0], str) or names[0] not in expected:
        raise ValueError("Nebius spot requires exactly one H200 or RTXPRO6000")
    if request.target.memory_gb != expected[names[0]]:
        raise ValueError("Nebius spot GPU memory must match the selected GPU")
    hardware = request.target.hardware
    if hardware and (hardware.accelerator_model != names[0] or hardware.accelerator_count != 1):
        raise ValueError("Nebius hardware identity conflicts with placement")
    return True


class DstackExecutionProvider:
    def __init__(
        self,
        gateway: DstackGateway,
        *,
        project: str,
        trust_bundle: Path | None = None,
        capacity_wait_seconds: int = 0,
    ) -> None:
        if capacity_wait_seconds < 0:
            raise ValueError("dstack capacity wait must not be negative")
        self._gateway = gateway
        self._project = project
        self._capacity_wait_seconds = capacity_wait_seconds
        # This is an instance-side path. It is deliberately not resolved or
        # inspected on the submitting machine.
        self._trust_bundle = trust_bundle

    @classmethod
    def from_sdk_environment(
        cls,
        *,
        project: str,
        python: Path,
        environment_file: Path | None = None,
        runtime_environment: Mapping[str, str] | None = None,
        runtime_secret_references: Mapping[str, str] | None = None,
        trust_bundle: Path | None = None,
        capacity_wait_seconds: int = 0,
    ) -> DstackExecutionProvider:
        return cls(
            DstackSdkBridge(
                python,
                environment_file=environment_file,
                runtime_environment=runtime_environment,
                runtime_secret_references=runtime_secret_references,
            ),
            project=project,
            trust_bundle=trust_bundle,
            capacity_wait_seconds=capacity_wait_seconds,
        )

    def _configuration(
        self,
        request: ExecutionRequest,
        *,
        allow_legacy_bundle: bool = False,
    ) -> dict[str, Any]:
        if request.bundle is not None and not allow_legacy_bundle:
            raise RuntimeError(
                "dstack no longer accepts execution bundles; pack and submit an immutable actual-job image"
            )
        placement = request.target.placement
        nebius = _nebius_spot(request)
        managed_run_storage = placement.get("managed_run_storage", False)
        if not isinstance(managed_run_storage, bool):
            raise ValueError("dstack managed_run_storage must be a boolean")
        gpu: dict[str, Any] = {"count": _integer(placement.get("gpu_count"), 1)}
        if names := _sequence(placement.get("gpu_names")):
            gpu["name"] = [str(name) for name in names]
        if request.target.memory_gb:
            minimum_memory = int(request.target.memory_gb)
            maximum_memory_value = placement.get("gpu_memory_max_gb")
            if maximum_memory_value is None:
                gpu["memory"] = f"{minimum_memory}GB.."
            else:
                maximum_memory = _integer(maximum_memory_value, 0)
                if maximum_memory < minimum_memory:
                    raise ValueError(
                        "dstack maximum GPU memory must be greater than or equal to the execution target minimum"
                    )
                gpu["memory"] = f"{minimum_memory}GB..{maximum_memory}GB"
        launch_environment = request.launch_environment(provider="dstack")
        recover_interruption = request.run_spec.stage == "train" and not nebius
        if recover_interruption:
            launch_environment["POSTTRAIN_INTERRUPTION_RECOVERY"] = "1"
        host_mounts = not (managed_run_storage or nebius)
        if self._trust_bundle is not None and host_mounts:
            launch_environment.update({_EXTRA_TRUST_VARIABLE: str(TRUST_BUNDLE_CONTAINER_PATH)})
        if not host_mounts:
            # These paths live on a managed volume for RunPod, or only inside
            # the disposable task container on Nebius.
            launch_environment.update(
                {
                    "HF_HOME": str(_MANAGED_RUN_STORAGE_ROOT / ".cache/huggingface"),
                    "TORCHINDUCTOR_CACHE_DIR": str(_MANAGED_RUN_STORAGE_ROOT / ".cache/compile/torchinductor"),
                    "TRITON_CACHE_DIR": str(_MANAGED_RUN_STORAGE_ROOT / ".cache/compile/triton"),
                }
            )
        shared_memory_gb = request.shared_memory_gb
        declared_host_memory = placement.get("host_memory_gb")
        host_memory_gb = (
            math.ceil(declared_host_memory)
            if isinstance(declared_host_memory, int | float) and not isinstance(declared_host_memory, bool)
            else shared_memory_gb
        )
        command = shlex.join(request.command)
        command = f"ulimit -n {POSTTRAIN_NOFILE_LIMIT} 2>/dev/null || true; exec {command}"
        configuration: dict[str, Any] = {
            "name": _run_name(request.idempotency_key),
            "image": request.image.value,
            "commands": [command],
            "working_dir": "/opt/posttrain/job",
            "env": list(request.environment_names),
            "_posttrain_launch_env": launch_environment,
            "resources": {
                "gpu": gpu,
                "disk": {"size": f"{_integer(placement.get('disk_gb'), 100)}GB.."},
                # dstack otherwise leaves Docker's 64 MiB /dev/shm, too small for
                # vLLM, NCCL and dataloader workers. The offer must have at
                # least that much RAM (or the declared host memory) for the
                # tmpfs to be fillable at all.
                "shm_size": f"{shared_memory_gb}GB",
                "memory": f"{host_memory_gb}GB..",
            },
            "priority": request.policy.priority,
            # Arbitrary runtime errors remain fail-fast. Training retries only
            # after dstack has authoritatively classified provider interruption;
            # the retained run workspace then supplies the recovery checkpoint.
            "retry": self._retry_policy(request, recover_interruption),
            "max_duration": request.policy.timeout_seconds,
            "tags": {
                "posttrain_run_id": request.run_spec.run_id,
                "posttrain_attempt": str(request.attempt),
                "posttrain_job_image_digest": request.image.digest,
                "posttrain_managed_run_storage": str(managed_run_storage).lower(),
            },
        }
        if fleets := _sequence(placement.get("fleets")):
            configuration["fleets"] = fleets
        if instances := _sequence(placement.get("instances")):
            configuration["instances"] = instances
        if backends := _sequence(placement.get("backends")):
            configuration["backends"] = backends
        if regions := _sequence(placement.get("regions")):
            configuration["regions"] = regions
        spot_policy = placement.get("spot_policy")
        if isinstance(spot_policy, str):
            configuration["spot_policy"] = spot_policy
        max_price = placement.get("max_price")
        if isinstance(max_price, int | float) and not isinstance(max_price, bool):
            configuration["max_price"] = float(max_price)
        if nebius:
            configuration["idle_duration"] = 0
            configuration["tags"]["posttrain_ephemeral_nebius"] = "true"
        if request.mounts and host_mounts:
            configuration["volumes"] = [
                {
                    "instance_path": str(mount.instance_path),
                    "path": str(mount.container_path),
                    "optional": mount.optional,
                }
                for mount in request.mounts
            ]
        if self._trust_bundle is not None and host_mounts:
            volumes = configuration.setdefault("volumes", [])
            volumes.append(
                {
                    "instance_path": str(self._trust_bundle),
                    "path": str(TRUST_BUNDLE_CONTAINER_PATH),
                    "optional": False,
                }
            )
            configuration["setup"] = [f"test -f {shlex.quote(str(TRUST_BUNDLE_CONTAINER_PATH))}"]
        return configuration

    def _retry_policy(self, request: ExecutionRequest, recover_interruption: bool) -> dict[str, Any] | bool:
        events: list[str] = []
        if self._capacity_wait_seconds:
            events.append("no-capacity")
        if recover_interruption:
            events.append("interruption")
        if not events:
            return False
        duration_by_event: dict[str, int] = {}
        max_attempts_by_event: dict[str, int] = {}
        if self._capacity_wait_seconds:
            duration_by_event["no-capacity"] = self._capacity_wait_seconds
        if recover_interruption:
            duration_by_event["interruption"] = _INTERRUPTION_RECOVERY_SECONDS
            max_attempts_by_event["interruption"] = _MAX_INTERRUPTION_RECOVERIES
        return {
            "on_events": events,
            # Backward-compatible fallback for older dstack servers. The
            # event-specific values are authoritative on the maintained fork.
            "duration": max(duration_by_event.values()),
            "duration_by_event": duration_by_event,
            "max_attempts_by_event": max_attempts_by_event,
        }

    def plan(self, request: ExecutionRequest) -> ExecutionPlan:
        configuration = self._configuration(request, allow_legacy_bundle=True)
        response = self._gateway.invoke(
            "plan",
            {"project": self._project, "configuration": configuration},
        )
        return ExecutionPlan(
            provider="dstack",
            request=request,
            native_plan_id=str(response.get("run_name") or configuration["name"]),
            details={
                "project": self._project,
                "run_name": str(response.get("run_name") or configuration["name"]),
                "offers": int(response.get("offers") or 0),
                "job_image": request.image.value,
                "submission_ready": request.bundle is None,
                "capacity_wait_seconds": self._capacity_wait_seconds,
                "shared_memory_gb": request.shared_memory_gb,
            },
        )

    def submit(self, plan: ExecutionPlan) -> ExecutionHandle:
        response = self._gateway.invoke(
            "submit",
            {
                "project": self._project,
                "configuration": self._configuration(plan.request),
            },
        )
        return ExecutionHandle(
            "dstack",
            str(response["run_name"]),
            plan.request.idempotency_key,
        )

    def status(self, handle: ExecutionHandle) -> ExecutionRecord:
        response = self._gateway.invoke(
            "status",
            {"project": self._project, "run_name": handle.provider_id},
        )
        native = str(response["status"]).lower()
        return ExecutionRecord(
            handle=handle,
            state=_STATE.get(native, "lost"),
            attempt=int(response.get("attempt") or 1),
            target_id=str(response.get("hostname") or "unassigned"),
            observed_at=datetime.now(UTC),
            native_state=native,
            message=str(response["message"]) if response.get("message") else None,
        )

    def logs(
        self,
        handle: ExecutionHandle,
        cursor: LogCursor | None = None,
        *,
        limit: int = 200,
        stream: ExecutionLogStream = "workload",
    ) -> LogPage:
        if limit < 1:
            raise ValueError("log limit must be positive")
        offset = (cursor or LogCursor()).offset
        response = self._gateway.invoke(
            "logs",
            {
                "project": self._project,
                "run_name": handle.provider_id,
                "diagnose": stream == "diagnostic",
            },
        )
        all_lines = tuple(str(value) for value in response.get("lines", ()))
        page = all_lines[offset : offset + limit]
        next_offset = offset + len(page)
        return LogPage(page, LogCursor(next_offset), next_offset < len(all_lines))

    @property
    def inventory_scope(self) -> str:
        return f"dstack project {self._project!r}"

    def active_executions_for_run(self, run_id: str) -> tuple[str, ...]:
        """Return active dstack runs tagged with one posttrain run id.

        Every posttrain dstack submission carries the ``posttrain_run_id``
        tag, so this proves provider attribution without a submission receipt.
        It raises when dstack cannot return a complete active-run inventory.
        """

        response = self._gateway.invoke("active_runs", {"project": self._project})
        runs = response.get("runs")
        if not isinstance(runs, list) or response.get("complete") is not True:
            raise RuntimeError("dstack active-run inventory is incomplete")
        return tuple(
            f"dstack:{item.get('run_name')} ({item.get('status')})"
            for item in runs
            if isinstance(item, Mapping) and item.get("posttrain_run_id") == run_id
        )

    def cancel(self, handle: ExecutionHandle) -> None:
        self._gateway.invoke(
            "cancel",
            {"project": self._project, "run_name": handle.provider_id},
        )

    def collect(self, handle: ExecutionHandle) -> ExecutionResult:
        record = self.status(handle)
        if record.state not in {"succeeded", "failed", "cancelled", "lost"}:
            raise RuntimeError(f"dstack run is not terminal: {record.native_state}")
        return ExecutionResult(record, 0 if record.state == "succeeded" else None)

    def cleanup(
        self,
        handle: ExecutionHandle,
        *,
        run_id: str,
        run_workspace: Path | None,
        runtime_image: RuntimeImageRef,
        local_image: str | None = None,
    ) -> ProviderCleanupResult:
        if not _RUN_ID.fullmatch(run_id):
            raise RuntimeError("dstack cleanup run id is not path-safe")
        if (
            run_workspace is None
            or not run_workspace.is_absolute()
            or run_workspace.name != run_id
            or run_workspace.parent == Path("/")
            or ".." in run_workspace.parts
        ):
            raise RuntimeError("dstack cleanup workspace must be one exact absolute run directory")
        record = self.status(handle)
        if record.state not in {"succeeded", "failed", "cancelled"}:
            raise RuntimeError("dstack run must be terminal and provider-visible before cleanup")
        hostname = record.target_id
        if hostname != "unassigned" and not _HOSTNAME.fullmatch(hostname):
            raise RuntimeError("dstack cleanup requires the terminal run's observed worker hostname")
        response = self._gateway.invoke(
            "cleanup_workspace",
            {
                "project": self._project,
                "source_run_name": handle.provider_id,
                "cleanup_run_name": _cleanup_name(handle.provider_id, run_id),
                "hostname": None if hostname == "unassigned" else hostname,
                "run_id": run_id,
                "workspace": str(run_workspace),
                "image": runtime_image.value,
            },
        )
        if (
            response.get("hostname") == hostname
            and response.get("workspace") == str(run_workspace)
            and response.get("workspace_state") == "no-host-mount"
            and response.get("emptied") is False
            and response.get("reclaimed_bytes") == 0
        ):
            return ProviderCleanupResult(
                handle,
                "provider-managed",
                "Nebius task used container-local storage without a worker workspace mount",
                workspace_disposition="not-created",
                workspace_reclaimed_bytes=0,
            )
        if (
            response.get("hostname") == hostname
            and response.get("workspace") == str(run_workspace)
            and response.get("workspace_state") == "provider-managed-deferred"
            and response.get("emptied") is False
            and response.get("reclaimed_bytes") == 0
        ):
            raise ProviderCleanupDeferred("dstack is still deleting the run-owned storage volume; retry cleanup")
        if (
            response.get("hostname") == hostname
            and response.get("workspace") == str(run_workspace)
            and response.get("workspace_state") == "deferred"
            and response.get("emptied") is False
            and response.get("reclaimed_bytes") == 0
        ):
            cleanup_run_name = response.get("cleanup_run_name")
            if not isinstance(cleanup_run_name, str) or not cleanup_run_name:
                raise RuntimeError("dstack deferred cleanup did not identify its provider task")
            cleanup_status = str(response.get("cleanup_status") or "pending")
            raise ProviderCleanupDeferred(
                f"exact-worker cleanup task {cleanup_run_name!r} is {cleanup_status}; "
                "retry the same immutable purge after dstack capacity is available"
            )
        if (
            hostname == "unassigned"
            and response.get("hostname") is None
            and response.get("workspace") == str(run_workspace)
            and response.get("workspace_state") == "not-created"
            and response.get("emptied") is False
            and response.get("reclaimed_bytes") == 0
        ):
            return ProviderCleanupResult(
                handle,
                "provider-managed",
                (
                    "dstack retained terminal run history; provider-native "
                    "assignment history proves no worker workspace was created"
                ),
                workspace_disposition="not-created",
                workspace_reclaimed_bytes=0,
            )
        if (
            response.get("hostname") == hostname
            and response.get("workspace") == str(run_workspace)
            and response.get("workspace_state") == "provider-managed-removed"
            and response.get("emptied") is True
            and response.get("reclaimed_bytes") == 0
        ):
            return ProviderCleanupResult(
                handle,
                "provider-managed",
                "dstack confirmed the run-owned storage volume is absent",
                workspace_disposition="removed",
                workspace_reclaimed_bytes=0,
            )
        if (
            response.get("hostname") != hostname
            or response.get("workspace") != str(run_workspace)
            or response.get("emptied") is not True
        ):
            raise RuntimeError("dstack cleanup task did not verify the exact worker workspace")
        reclaimed = response.get("reclaimed_bytes")
        if isinstance(reclaimed, bool) or not isinstance(reclaimed, int) or reclaimed < 0:
            raise RuntimeError("dstack cleanup task returned invalid reclaimed bytes")
        detail = (
            "; its log with the reclaimed byte count is unavailable"
            if response.get("reclaimed_bytes_evidence") == "unavailable"
            else ""
        )
        return ProviderCleanupResult(
            handle,
            "provider-managed",
            (f"dstack retained run history and emptied the exact run workspace on {hostname}{detail}"),
            workspace_disposition="removed",
            workspace_reclaimed_bytes=reclaimed,
        )
