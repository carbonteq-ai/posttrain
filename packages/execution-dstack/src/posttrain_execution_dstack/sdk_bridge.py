"""Standalone JSON bridge to dstack's Python SDK.

This file intentionally imports no framework package so it can run in dstack's
Pydantic-1 environment while the caller remains in the framework's Pydantic-2
environment.
"""

from __future__ import annotations

import json
import re
import sys
import time

from dstack.api import Client, Task, VirtualRepo
from native_state import assignment_state

_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_TERMINAL = frozenset({"terminated", "failed", "done"})
_RECLAIMED_PREFIX = "POSTTRAIN_CLEANUP_RECLAIMED_BYTES="
_CLEANUP_CAPACITY_WAIT_SECONDS = 86_400


def _client(payload):
    return Client.from_config(project_name=payload["project"])


def _configuration(payload):
    configuration = dict(payload["configuration"])
    launch_environment = configuration.pop("_posttrain_launch_env", {})
    runtime_environment = configuration.pop("_posttrain_runtime_env", {})
    runtime_secret_references = configuration.pop("_posttrain_runtime_secret_refs", {})
    if not isinstance(launch_environment, dict):
        raise RuntimeError("invalid posttrain launch environment")
    if not isinstance(runtime_environment, dict) or not all(
        isinstance(name, str) and isinstance(value, str) for name, value in runtime_environment.items()
    ):
        raise RuntimeError("invalid posttrain runtime environment")
    if not isinstance(runtime_secret_references, dict) or not all(
        isinstance(name, str) and isinstance(value, str) for name, value in runtime_secret_references.items()
    ):
        raise RuntimeError("invalid posttrain runtime secret references")
    environment = configuration.get("env")
    if isinstance(environment, list):
        if not all(isinstance(name, str) for name in environment):
            raise RuntimeError("invalid dstack execution environment")
        missing = [
            name for name in environment if name not in runtime_environment and name not in runtime_secret_references
        ]
        if missing:
            raise RuntimeError("required execution environment names are unavailable from posttrain.env")
        configuration["env"] = {
            name: (
                "${{ secrets." + runtime_secret_references[name] + " }}"
                if name in runtime_secret_references
                else runtime_environment[name]
            )
            for name in environment
        }
    if launch_environment:
        configured_environment = configuration.setdefault("env", {})
        if not isinstance(configured_environment, dict):
            raise RuntimeError("invalid dstack execution environment")
        configured_environment.update({str(name): str(value) for name, value in launch_environment.items()})
    if configuration.get("tags", {}).get("posttrain_ephemeral_nebius") == "true":
        scoped_env = configuration.get("env") or {}
        if (
            "TRACKIO_WRITE_TOKEN" in scoped_env
            and scoped_env["TRACKIO_WRITE_TOKEN"] != "${{ secrets.TRACKIO_WRITE_TOKEN }}"
        ):
            raise RuntimeError("Nebius requires a project-scoped Trackio secret")
    return Task(**configuration)


def _value(item):
    return getattr(item, "value", item)


def _check_spot_spec(expected, spec):
    """Check what the scheduler accepted, including any server policy rewrite."""
    profile = spec.merged_profile
    configuration = spec.configuration
    tags = configuration.tags or {}
    if (
        [_value(b) for b in profile.backends or []] != ["nebius"]
        or _value(profile.spot_policy) != "spot"
        or profile.max_price != expected["max_price"]
        or profile.max_duration != expected["max_duration"]
        or profile.idle_duration != 0
        or list(profile.regions or []) != list(expected.get("regions") or [])
        or profile.fleets
        or profile.instances
        or configuration.volumes
        or configuration.image != expected["image"]
        or configuration.resources.gpu.name != expected["resources"]["gpu"]["name"]
        or configuration.resources.gpu.count.min != 1
        or configuration.resources.gpu.count.max != 1
        or spec.run_name != expected["name"]
        or any(tags.get(k) != v for k, v in expected["tags"].items())
    ):
        raise RuntimeError("dstack changed the Nebius spot placement or job identity")
    if profile.retry:
        events = [_value(event) for event in getattr(profile.retry, "on_events", None) or []]
        if events != ["no-capacity"]:
            raise RuntimeError("Nebius spot can retry only a pre-start capacity wait")


def _check_spot_plan(payload, native):
    expected = payload["configuration"]
    if expected.get("tags", {}).get("posttrain_ephemeral_nebius") != "true":
        return
    if native.project_name != payload["project"] or len(native.job_plans) != 1:
        raise RuntimeError("wrong Nebius dstack project or job count")
    _check_spot_spec(expected, native.run_spec)
    if native.effective_run_spec is not None:
        _check_spot_spec(expected, native.effective_run_spec)
    gpu = expected["resources"]["gpu"]
    minimum_memory = int(gpu["memory"].split("GB", 1)[0]) * 1024
    minimum_disk = int(expected["resources"]["disk"]["size"].split("GB", 1)[0]) * 1024
    for offer in native.job_plans[0].offers:
        resources = offer.instance.resources
        if (
            _value(offer.backend) != "nebius"
            or resources.spot is not True
            or not 0 < offer.price <= expected["max_price"]
            or len(resources.gpus) != 1
            or resources.gpus[0].name != gpu["name"][0]
            or resources.gpus[0].memory_mib < minimum_memory
            or resources.disk is None
            or resources.disk.size_mib < minimum_disk
            or (expected.get("regions") and offer.region not in expected["regions"])
        ):
            raise RuntimeError("dstack returned an incompatible Nebius spot offer")


def plan(payload):
    configuration = _configuration(payload)
    native = _client(payload).runs.get_run_plan(
        configuration=configuration,
        repo=VirtualRepo(),
    )
    _check_spot_plan(payload, native)
    offers = sum(len(job.offers) for job in native.job_plans)
    return {"run_name": configuration.name, "offers": offers}


def submit(payload):
    client = _client(payload)
    configuration = _configuration(payload)
    run = client.runs.get(configuration.name)
    if run is None:
        native = client.runs.get_run_plan(
            configuration=configuration,
            repo=VirtualRepo(),
        )
        _check_spot_plan(payload, native)
        run = client.runs.apply_plan(
            run_plan=native,
            repo=VirtualRepo(),
            reserve_ports=False,
        )
    elif payload["configuration"].get("tags", {}).get("posttrain_ephemeral_nebius") == "true":
        _check_spot_spec(payload["configuration"], run._run.run_spec)
    return {"run_name": run.name}


def status(payload):
    run = _client(payload).runs.get(payload["run_name"])
    if run is None:
        return {"status": "lost", "hostname": None, "attempt": 1}
    run.refresh()
    native = str(getattr(run.status, "value", run.status)).lower()
    try:
        hostname = run.hostname
    except (AttributeError, RuntimeError, ValueError):
        hostname = None
    message = (
        getattr(run._run, "error", None)
        or getattr(run._run, "status_message", None)
        or getattr(run._run, "termination_reason", None)
    )
    return {
        "status": native,
        "hostname": hostname,
        "attempt": 1,
        "message": str(message)[:500] if message else None,
    }


def logs(payload):
    run = _client(payload).runs.get(payload["run_name"])
    if run is None:
        return {"lines": []}
    lines = []
    for value in run.logs(replica_num=0, job_num=0, diagnose=bool(payload.get("diagnose", False))):
        lines.extend(value.decode("utf-8", errors="replace").splitlines())
    return {"lines": lines}


def cancel(payload):
    run = _client(payload).runs.get(payload["run_name"])
    if run is None:
        return {"cancelled": False, "missing": True}
    native = str(getattr(run.status, "value", run.status)).lower()
    if native not in {"terminated", "failed", "done"}:
        run.stop(abort=False)
        return {"cancelled": True, "missing": False}
    return {"cancelled": False, "missing": False}


_ACTIVE_LIST_LIMIT = 100


def active_runs(payload):
    """List non-terminal runs with their posttrain run-id tag (read-only)."""

    runs = _client(payload).runs.list()
    active = []
    for run in runs:
        native = str(getattr(run.status, "value", run.status)).lower()
        if native in _TERMINAL:
            continue
        configuration = getattr(getattr(run._run, "run_spec", None), "configuration", None)
        tags = getattr(configuration, "tags", None) or {}
        active.append(
            {
                "run_name": run.name,
                "status": native,
                "posttrain_run_id": tags.get("posttrain_run_id") if isinstance(tags, dict) else None,
            }
        )
    # dstack returns at most one page of active runs. A full page cannot prove
    # that a run id is absent from the remainder.
    return {"runs": active, "complete": len(runs) < _ACTIVE_LIST_LIMIT}


def _native_status(run):
    run.refresh()
    return str(getattr(run.status, "value", run.status)).lower()


def _managed_run_storage_name(run):
    """Return dstack's deterministic run-owned volume name when configured.

    The server writes the managed volume mount into the retained effective run
    spec before provisioning. This also recognizes runs submitted before the
    explicit Posttrain marker was added.
    """

    native = run._run
    try:
        configuration = native.run_spec.configuration
        native_run_id = str(native.id).replace("-", "")
    except AttributeError:
        return None
    tags = getattr(configuration, "tags", None) or {}
    marked = tags.get("posttrain_managed_run_storage") == "true"
    expected_name = f"run-{native_run_id}"
    volumes = getattr(configuration, "volumes", None) or ()
    retained = any(getattr(volume, "name", None) == expected_name for volume in volumes)
    return expected_name if marked or retained else None


def _managed_run_storage_cleanup(client, source, workspace, hostname):
    volume_name = _managed_run_storage_name(source)
    if volume_name is None:
        return None
    active_names = {str(volume.name) for volume in client.client.volumes.list(project_name=client.project)}
    if volume_name in active_names:
        return {
            "cleanup_run_name": None,
            "cleanup_status": "provider-storage-deleting",
            "hostname": hostname,
            "workspace": workspace,
            "workspace_state": "provider-managed-deferred",
            "emptied": False,
            "reclaimed_bytes": 0,
        }
    return {
        "cleanup_run_name": None,
        "hostname": hostname,
        "workspace": workspace,
        "workspace_state": "provider-managed-removed",
        "emptied": True,
        "reclaimed_bytes": 0,
    }


def _cleanup_command():
    cleanup_path = "/opt/posttrain/cleanup"
    return "\n".join(
        (
            "set -eu",
            (
                # printf, not print: awk prints large totals as 4.63293e+09.
                "before=$(find " + cleanup_path + " -mindepth 1 -printf '%s\\n' "
                "| awk '{total += $1} END {printf \"%.0f\\n\", total}')"
            ),
            ("find " + cleanup_path + " -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +"),
            ('test -z "$(find ' + cleanup_path + ' -mindepth 1 -print -quit)"'),
            'printf "' + _RECLAIMED_PREFIX + '%s\\n" "$before"',
        )
    )


def _apply_cleanup_when_worker_is_available(client, base_configuration):
    """Submit or resume one exact-worker cleanup task.

    A terminal training run can be followed immediately by another job on the
    same single-slot worker. dstack then reports no offer even though the
    worker is healthy and will become idle later. Cleanup is resumable
    control-plane work, so persist a provider-native no-capacity retry instead
    of holding the caller open or turning this normal race into a failed purge.
    """

    cleanup_name = str(base_configuration["name"])
    cleanup_run = client.runs.get(cleanup_name)
    if cleanup_run is not None and _native_status(cleanup_run) in {"failed", "terminated"}:
        # Keep failed tasks as diagnostic history. Resume the first existing
        # non-failed retry before allocating another deterministic name; a
        # polling purge must never multiply queued exact-worker tasks.
        for retry in range(1, 100):
            retry_name = f"{cleanup_name}-retry-{retry}"
            retry_run = client.runs.get(retry_name)
            if retry_run is None:
                base_configuration = {**base_configuration, "name": retry_name}
                cleanup_run = None
                break
            if _native_status(retry_run) not in {"failed", "terminated"}:
                return retry_run
        else:
            raise RuntimeError("dstack cleanup task retry names are exhausted")
    if cleanup_run is not None:
        return cleanup_run

    deferred_plan = None
    for gpu_count in (0, 1):
        configuration = Task(
            **base_configuration,
            resources={"gpu": {"count": gpu_count}, "disk": {"size": "100GB.."}},
        )
        plan = client.runs.get_run_plan(
            configuration=configuration,
            repo=VirtualRepo(),
        )
        if deferred_plan is None:
            deferred_plan = plan
        if any(job.offers for job in plan.job_plans):
            return client.runs.apply_plan(
                run_plan=plan,
                repo=VirtualRepo(),
                reserve_ports=False,
            )
    # With retry.on_events=no-capacity, applying the first zero-offer plan is
    # intentional: dstack durably holds the exact-worker task until capacity is
    # available. A later purge apply observes this same deterministic task.
    if deferred_plan is None:
        raise RuntimeError("exact-worker cleanup planning returned no resource shapes")
    return client.runs.apply_plan(
        run_plan=deferred_plan,
        repo=VirtualRepo(),
        reserve_ports=False,
    )


def cleanup_workspace(payload):
    client = _client(payload)
    source = client.runs.get(payload["source_run_name"])
    if source is None:
        raise RuntimeError("cleanup source run is unavailable")
    native = _native_status(source)
    if native not in _TERMINAL:
        raise RuntimeError("cleanup source run is not terminal")

    run_id = str(payload["run_id"])
    workspace = str(payload["workspace"])
    if not _RUN_ID.fullmatch(run_id):
        raise RuntimeError("cleanup run id is not path-safe")
    if not workspace.startswith("/") or workspace.rstrip("/").split("/")[-1] != run_id:
        raise RuntimeError("cleanup workspace is not the exact run directory")
    if "/../" in workspace or workspace.endswith("/.."):
        raise RuntimeError("cleanup workspace contains parent traversal")

    expected_hostname = payload.get("hostname")
    try:
        observed_hostname = source.hostname
    except (AttributeError, RuntimeError, ValueError):
        observed_hostname = None
    # A disposable task never mounted the host's run directory. Do not
    # schedule a cleanup GPU for a path that was never attached.
    spec = getattr(getattr(source, "_run", None), "run_spec", None)
    configuration = getattr(spec, "configuration", None)
    tags = getattr(configuration, "tags", None) or {}
    if spec is not None and configuration is not None and tags.get("posttrain_ephemeral_nebius") == "true":
        if (
            tags.get("posttrain_run_id") != run_id
            or configuration.volumes
            or [_value(b) for b in spec.merged_profile.backends or []] != ["nebius"]
            or _value(spec.merged_profile.spot_policy) != "spot"
            or observed_hostname != expected_hostname
        ):
            raise RuntimeError("cannot verify Nebius container-local workspace")
        return {
            "hostname": expected_hostname or "unassigned",
            "workspace": workspace,
            "workspace_state": "no-host-mount",
            "emptied": False,
            "reclaimed_bytes": 0,
        }
    managed_cleanup = _managed_run_storage_cleanup(
        client,
        source,
        workspace,
        observed_hostname or "unassigned",
    )
    if managed_cleanup is not None:
        return managed_cleanup
    if not observed_hostname:
        if native not in {"failed", "terminated"} or assignment_state(source._run) != "never-assigned":
            raise RuntimeError(
                "cleanup source run has no worker hostname but assignment history is not conclusively empty"
            )
        return {
            "cleanup_run_name": None,
            "hostname": None,
            "workspace": workspace,
            "workspace_state": "not-created",
            "emptied": False,
            "reclaimed_bytes": 0,
        }
    if not isinstance(expected_hostname, str) or observed_hostname != expected_hostname:
        raise RuntimeError("cleanup source run worker does not match")

    base_configuration = {
        "name": str(payload["cleanup_run_name"]),
        "image": str(payload["image"]),
        "commands": [_cleanup_command()],
        # Cleanup is short control-plane work that releases run-scoped worker
        # storage. Give an already-queued cleanup precedence over new workload
        # without preempting a workload that is already running.
        "priority": 100,
        "instances": [{"hostname": expected_hostname}],
        "volumes": [
            {
                "instance_path": workspace,
                "path": "/opt/posttrain/cleanup",
                "optional": False,
            }
        ],
        "retry": {
            "on_events": ["no-capacity"],
            "duration": _CLEANUP_CAPACITY_WAIT_SECONDS,
        },
        "max_duration": 300,
        "tags": {
            "posttrain_cleanup_run_id": run_id,
            "posttrain_cleanup_source_run": str(payload["source_run_name"]),
        },
    }
    cleanup_run = _apply_cleanup_when_worker_is_available(client, base_configuration)

    deadline = time.monotonic() + 300
    cleanup_status = _native_status(cleanup_run)
    if cleanup_status in {"pending", "submitted", "provisioning"}:
        return {
            "cleanup_run_name": cleanup_run.name,
            "cleanup_status": cleanup_status,
            "hostname": expected_hostname,
            "workspace": workspace,
            "workspace_state": "deferred",
            "emptied": False,
            "reclaimed_bytes": 0,
        }
    while cleanup_status not in _TERMINAL and time.monotonic() < deadline:
        time.sleep(2)
        cleanup_status = _native_status(cleanup_run)
    if cleanup_status != "done":
        raise RuntimeError(f"exact-worker cleanup task did not succeed (status={cleanup_status})")

    # The task exits 0 only after verifying the workspace is empty, so "done" is
    # the emptiness proof; its log line adds the reclaimed byte count. dstack can
    # serve a finished job's logs a moment late, so read them a few times.
    reclaimed = _reclaimed_bytes_from_logs(cleanup_run)
    return {
        "cleanup_run_name": cleanup_run.name,
        "hostname": expected_hostname,
        "workspace": workspace,
        "emptied": True,
        "reclaimed_bytes": reclaimed if reclaimed is not None else 0,
        **({} if reclaimed is not None else {"reclaimed_bytes_evidence": "unavailable"}),
    }


_CLEANUP_LOG_ATTEMPTS = 6
_CLEANUP_LOG_INTERVAL_SECONDS = 5.0
_RECLAIMED_VALUE = re.compile(r"\d+(?:\.\d*)?(?:[eE][+-]?\d+)?")


def parse_reclaimed_bytes(lines) -> int | None:
    """The reclaimed byte count a cleanup task printed, if any.

    Tasks before 0.4.12 printed awk's default number format, which is
    scientific for totals above about two gigabytes (``4.63293e+09``); those
    are accepted, rounded to whole bytes.
    """

    reclaimed = None
    for line in lines:
        if line.startswith(_RECLAIMED_PREFIX):
            raw = line.removeprefix(_RECLAIMED_PREFIX).strip()
            if _RECLAIMED_VALUE.fullmatch(raw):
                reclaimed = int(round(float(raw)))
    return reclaimed


def _reclaimed_bytes_from_logs(cleanup_run, *, sleep=time.sleep):
    for attempt in range(_CLEANUP_LOG_ATTEMPTS):
        lines = []
        for value in cleanup_run.logs(replica_num=0, job_num=0):
            lines.extend(value.decode("utf-8", errors="replace").splitlines())
        reclaimed = parse_reclaimed_bytes(lines)
        if reclaimed is not None:
            return reclaimed
        if attempt + 1 < _CLEANUP_LOG_ATTEMPTS:
            sleep(_CLEANUP_LOG_INTERVAL_SECONDS)
    return None


def main():
    action = sys.argv[1]
    payload = json.load(sys.stdin)
    handlers = {
        "plan": plan,
        "submit": submit,
        "status": status,
        "logs": logs,
        "cancel": cancel,
        "cleanup_workspace": cleanup_workspace,
        "active_runs": active_runs,
    }
    result = handlers[action](payload)
    json.dump(result, sys.stdout, sort_keys=True, separators=(",", ":"))


if __name__ == "__main__":
    main()
