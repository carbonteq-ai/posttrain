"""Exercise machine routing through real admission and receipt restoration."""

from __future__ import annotations

import asyncio
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from posttrain.catalog import ProjectLayout, load_project_layout
from posttrain.common import ContractError, ExecutionTarget
from posttrain.execution import (
    ExecutionHandle,
    ExecutionPlan,
    ExecutionRecord,
    ExecutionSubmissionStore,
    ProjectControlLocator,
    ProviderCleanupResult,
    RuntimeImageRef,
)
from posttrain.tracking import RunSpec
from posttrain_cli import execution_provider, purge_surface
from posttrain_cli.commands.controller import controller_sweep
from posttrain_cli.execution_config import LaunchOverrides, load_local_execution_config, provider_binding_fingerprint
from posttrain_cli.execution_planning import PackedJobExecution, PlannedJobExecution, plan_job_launch


@pytest.fixture
def machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[ProjectLayout, Path]:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    control = tmp_path / ".posttrain"
    control.mkdir()
    (control / "project.toml").write_text(
        'schema_version = 1\nproject_id = "routing"\ncatalog_overlays = []\nstate = "state"\ntracking = "none"\n'
    )
    config = tmp_path / "config/posttrain/config.toml"
    config.parent.mkdir(parents=True)
    credentials = config.parent / "dstack.env"
    credentials.touch(mode=0o600)
    spot = config.parent / "spot.env"
    spot.touch(mode=0o600)
    spot.write_text(
        "DSTACK_PROJECT=isolated\nDSTACK_SERVER_URL=https://example.invalid\n"
        "DSTACK_TOKEN=fixture\nREQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt\n"
    )
    config.write_text(
        'schema_version = 1\nmachine_name = "test-machine"\ndefault_provider = "dstack"\n'
        '[providers.dstack]\nproject = "main"\nnebius_spot_project = "isolated"\n'
        'nebius_spot_credentials = "spot"\n'
        f'python = "{sys.executable}"\ncredentials = "scheduler"\n'
        '[credentials.scheduler]\nfile = "dstack.env"\n'
        '[credentials.spot]\nfile = "spot.env"\n'
    )
    return load_project_layout(tmp_path), config


def _package(layout: ProjectLayout, backend: str = "nebius") -> Any:
    spec = RunSpec(
        project_id=layout.project_id,
        work_package_id="train/example",
        stage="train",
        run_id="example-run",
        job_kind="train.grpo",
        job_definition_version="train/grpo@1",
    )
    return SimpleNamespace(
        layout=layout,
        local_config=load_local_execution_config(layout, resolve_registry=False),
        target=ExecutionTarget(
            "targets/example", "1", "nvidia-cuda", 141, placement={"backends": [backend], "spot_policy": "spot"}
        ),
        target_source="job",
        runtime_profile="framework/online-rl@1",
        runtime_profile_source="job",
        prepared=SimpleNamespace(
            recipe_job=SimpleNamespace(kind=spec.job_kind),
            definition=SimpleNamespace(id=spec.job_definition_version),
            seats={},
            spec=spec,
        ),
        pack_plan=SimpleNamespace(spec=SimpleNamespace(runtime_variant="online-rl")),
    )


@pytest.mark.parametrize(
    "value", ["", 'nebius_spot_project = "main"', 'nebius_spot_project = " "', "nebius_spot_project = 1"]
)
def test_nebius_requires_a_separate_project(machine: tuple[ProjectLayout, Path], value: str) -> None:
    layout, config = machine
    config.write_text(config.read_text().replace('nebius_spot_project = "isolated"', value))
    with pytest.raises(ContractError, match="nebius_spot_project"):
        plan_job_launch(_package(layout), overrides=LaunchOverrides(provider="dstack", timeout_seconds=120))


@pytest.mark.parametrize("value", ["", 'nebius_spot_credentials = "scheduler"', 'nebius_spot_credentials = "unknown"'])
def test_nebius_requires_a_dedicated_credential_source(machine: tuple[ProjectLayout, Path], value: str) -> None:
    layout, config = machine
    config.write_text(config.read_text().replace('nebius_spot_credentials = "spot"', value))
    with pytest.raises(ContractError, match="nebius_spot_credentials"):
        plan_job_launch(_package(layout), overrides=LaunchOverrides(provider="dstack", timeout_seconds=120))


@pytest.mark.parametrize("field", ["DSTACK_PROJECT", "DSTACK_SERVER_URL", "DSTACK_TOKEN"])
def test_no_fallback_to_an_ambient_admin_account(
    machine: tuple[ProjectLayout, Path], monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    layout, config = machine
    spot = config.parent / "spot.env"
    monkeypatch.setenv(field, "ambient")
    spot.write_text(spot.read_text().replace(field + "=", "#" + field + "="))
    with pytest.raises(ContractError, match="Nebius credentials"):
        plan_job_launch(_package(layout), overrides=LaunchOverrides(provider="dstack", timeout_seconds=120))


def test_nebius_cannot_launch_locally(machine: tuple[ProjectLayout, Path]) -> None:
    layout, _ = machine
    with pytest.raises(ContractError, match="--provider dstack"):
        plan_job_launch(_package(layout), overrides=LaunchOverrides(provider="local"))


@pytest.mark.parametrize("provider", ["local", "dstack"])
@pytest.mark.parametrize(
    ("target_id", "placement"),
    [
        ("targets/nebius-h200", {}),
        ("targets/nebius-h200", {"backends": ["runpod"]}),
        ("targets/example", {"backends": ["runpod", "nebius"]}),
        ("targets/example", {"backends": "nebius"}),
        ("targets/example", {"backends": [" NEBIUS "]}),
        ("targets/example", {"backends": {"type": "nebius"}}),
    ],
)
def test_malformed_nebius_routes_fail_before_packing(
    machine: tuple[ProjectLayout, Path], provider: str, target_id: str, placement: dict[str, Any]
) -> None:
    layout, _ = machine
    package = _package(layout)
    package.target = ExecutionTarget(target_id, "1", "nvidia-cuda", placement=placement)
    with pytest.raises(ContractError, match="placement.backends"):
        plan_job_launch(package, overrides=LaunchOverrides(provider=provider, timeout_seconds=120))


@pytest.mark.parametrize(("backend", "project"), [("nebius", "isolated"), ("runpod", "main")])
def test_controller_restores_the_project_after_machine_changes(
    machine: tuple[ProjectLayout, Path], monkeypatch: pytest.MonkeyPatch, backend: str, project: str
) -> None:
    layout, config = machine
    calls: list[tuple[str, str]] = []
    package = _package(layout, backend)

    class Provider:
        project: str

        @classmethod
        def from_sdk_environment(cls, *, project: str, **kwargs):
            assert kwargs["environment_file"] == config.parent / ("spot.env" if project == "isolated" else "dstack.env")
            instance = cls()
            instance.project = project
            return instance

        def plan(self, request):
            calls.append(("plan", self.project))
            return ExecutionPlan("dstack", request, "provider-run")

        def submit(self, plan):
            calls.append(("submit", self.project))
            return ExecutionHandle("dstack", "provider-run", plan.request.idempotency_key)

        def status(self, handle):
            calls.append(("status", self.project))
            return ExecutionRecord(handle, "running", 1, package.target.id, datetime.now(UTC), "RUNNING")

        def cancel(self, handle):
            calls.append(("cancel", self.project))

        def cleanup(self, handle, **kwargs):
            calls.append(("cleanup", self.project))
            return ProviderCleanupResult(handle, "provider-managed", "fixture")

    monkeypatch.setattr(
        execution_provider,
        "_import_provider",
        lambda *args, **kwargs: SimpleNamespace(DstackExecutionProvider=Provider),
    )
    launch = plan_job_launch(package, overrides=LaunchOverrides(provider="dstack", timeout_seconds=120))
    context: Any = SimpleNamespace(manifest=SimpleNamespace(package_key="a" * 64))
    image: Any = SimpleNamespace(image=RuntimeImageRef(f"registry.test/posttrain@sha256:{'b' * 64}"))
    prepared = PackedJobExecution(PlannedJobExecution(package, launch), context, image).prepare_submission()
    assert prepared.provider_source.endpoint_scope == project
    assert prepared.provider_source.credential_file == config.parent / (
        "spot.env" if project == "isolated" else "dstack.env"
    )
    default = provider_binding_fingerprint(package.local_config, "dstack")
    assert (prepared.provider_source.binding_fingerprint == default) == (backend == "runpod")
    assert package.local_config.dstack.project == "main"
    execution_provider.execution_admission_service(layout).enqueue(
        prepared.provider_plan,
        initial_service=prepared.service,
        provider_source=prepared.provider_source,
        evidence_source=prepared.evidence_source,
        control_locator=ProjectControlLocator(layout.project_id, layout.root.as_uri(), layout.state.as_uri()),
    )
    run_id = launch.run_spec.run_id
    assert ExecutionSubmissionStore(layout.state).load(run_id).provider_source == prepared.provider_source
    config.write_text(
        config.read_text()
        .replace('"main"', '"another"')
        .replace('nebius_spot_project = "isolated"', "")
        .replace('nebius_spot_credentials = "spot"', "")
    )
    events = asyncio.run(controller_sweep(layout))
    assert [event["action"] for event in events] == ["observe"]
    restored = execution_provider.execution_admission_service(layout)
    assert restored.get(run_id).provider_source == prepared.provider_source
    restored.cancel(run_id)
    execution_provider.execution_service_for_run(layout, run_id).cleanup(run_id)
    assert calls == [(action, project) for action in ("plan", "submit", "status", "cancel", "cleanup")]


def test_orphan_checks_include_both_projects(
    machine: tuple[ProjectLayout, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, _ = machine

    def provider(layout, config, name):
        project = config.dstack.project
        assert config.dstack.environment_file.name == ("spot.env" if project == "isolated" else "dstack.env")
        return SimpleNamespace(
            inventory_scope=project,
            active_executions_for_run=lambda run_id: ("spot-worker",) if project == "isolated" else (),
        )

    monkeypatch.setattr(purge_surface, "_inventory_provider", provider)
    inventory, _ = purge_surface._orphan_provider_inventory(layout, "missing", "dstack")
    assert inventory.checked == ("machine admission ledger", "main", "isolated")
    assert inventory.active == ("spot-worker",)
