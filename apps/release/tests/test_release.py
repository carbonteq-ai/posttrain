"""Release tooling, and the boundary that keeps it away from consumers."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tomllib
import zipfile
from pathlib import Path
from shutil import which
from typing import Any

import posttrain_release.versioning as versioning
import pytest
from posttrain.runtime_images import (
    BASE_LOCK,
    RUNTIME_VARIANTS,
    VERL_BACKEND_LOCK,
    backend_runtime_identity,
    constraint_lock,
    lock_digest,
)
from posttrain.runtime_images.manifest import ManifestError, PublishedImage, PublishedManifest, load_manifest
from posttrain_release.artifacts import create_distribution_receipt, verify_distribution_receipt
from posttrain_release.candidate import next_candidate_version
from posttrain_release.cli import main
from posttrain_release.fork_ledger import load_fork_ledger, render_fork_ledger, verify_required_fork_index
from posttrain_release.manifest_render import render_manifest
from posttrain_release.promotion import create_promotion_receipt
from posttrain_release.readiness import (
    create_readiness_receipt,
    required_check_names,
    run_readiness,
    verify_readiness_receipt,
    write_readiness_receipt,
)
from posttrain_release.repository_audit import evaluate_repository, inspect_repository
from posttrain_release.retirement import create_retirement_completion, create_retirement_preflight
from posttrain_release.runtime_lock import (
    _restrict_hashes_to_workspace,
    export_runtime_workspace_lock,
    materialize_runtime_lock,
    synchronize_runtime_profile_pins,
)
from posttrain_release.versioning import (
    check_release,
    lock_dependencies,
    prepare_release,
    stage_release,
)

_REPOSITORY_ROOT_DEPTH = 3


def test_parallel_runtime_publication_has_a_small_fixed_worker_bound() -> None:
    import posttrain_release.publish as publish

    assert publish._MAX_PARALLEL_KIND_BUILDS == 2


def _fake_dstack(tmp_path: Path, responses: list[str]) -> tuple[Path, Path]:
    response_root = tmp_path / "dstack-responses"
    response_root.mkdir()
    for index, response in enumerate(responses, start=1):
        (response_root / str(index)).write_text(response, encoding="utf-8")
    (response_root / "last").write_text(responses[-1], encoding="utf-8")
    state = tmp_path / "dstack-attempts"
    executable = tmp_path / "dstack"
    executable.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
state="${FAKE_DSTACK_STATE:?}"
responses="${FAKE_DSTACK_RESPONSES:?}"
attempt=0
if [[ -f "${state}" ]]; then
  attempt="$(<"${state}")"
fi
attempt="$((attempt + 1))"
printf '%s' "${attempt}" >"${state}"
response="${responses}/${attempt}"
if [[ ! -f "${response}" ]]; then
  response="${responses}/last"
fi
command cat "${response}"
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    return executable, state


def _dstack_fleet(*, status: str = "idle") -> str:
    return json.dumps(
        {
            "id": "fleet-1",
            "name": "local-gpu-workers",
            "status": "active",
            "instances": [
                {
                    "id": "worker-1",
                    "instance_num": 1,
                    "hostname": "carbonteq-ai-workstation.lan",
                    "status": status,
                    "health_status": "healthy",
                    "unreachable": False,
                    "total_blocks": 1,
                    "instance_type": {
                        "resources": {
                            "gpus": [{"name": "RTXPRO6000", "vendor": "nvidia", "memory_mib": 98304}],
                            "cpus": 32,
                            "memory_mib": 60856,
                            "disk": {"size_mib": 1200803},
                        }
                    },
                }
            ],
        }
    )


def _version_repository(root: Path, version: str = "0.2.5") -> None:
    (root / "release").mkdir(parents=True)
    (root / "release" / "manifest.toml").write_text(
        f'schema_version = 1\nversion = "{version}"\n',
        encoding="utf-8",
    )
    (root / "pyproject.toml").write_text(
        """[dependency-groups]
dev = []

[tool.uv.workspace]
members = ["packages/*"]

[tool.uv]
package = false
""",
        encoding="utf-8",
    )
    train = root / "packages/train"
    train.mkdir(parents=True)
    train.joinpath("pyproject.toml").write_text(
        """[project]
name = "posttrain-train"
version = "0.0.0"
dependencies = ["posttrain-common"]

[project.optional-dependencies]
trl = ["trl==1.9.2.post1"]

[tool.posttrain.trl]
version = "1.9.2.post1"
release-tag = "carbonteq-v1.9.2.post1"
source-revision = "91b0ce707631d503fbed337b42444a9d3fac3acb"
wheel-sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
sdist-sha256 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
""",
        encoding="utf-8",
    )
    (root / "uv.lock").write_text(
        """version = 1
revision = 3
requires-python = ">=3.13"

[[package]]
name = "posttrain-train"
version = "0.0.0"
source = { editable = "packages/train" }
dependencies = [
    { name = "posttrain-common" },
]
""",
        encoding="utf-8",
    )
    digest = __import__("hashlib").sha256((root / "uv.lock").read_bytes()).hexdigest()
    catalog = root / "packages/catalog/src/posttrain/catalog/base"
    catalog.mkdir(parents=True)
    (catalog / "training.yaml").write_text(
        "training:\n  example:\n    backend_options:\n      dependency_lock: trl-fork@current\n",
        encoding="utf-8",
    )
    (catalog / "locks.toml").write_text(
        f"""schema_version = 1

[locks."trl-fork@current"]
source = "uv.lock"
source_revision = "91b0ce707631d503fbed337b42444a9d3fac3acb"
dependency_lock_sha256 = "{digest}"
""",
        encoding="utf-8",
    )


def _image(name: str, variant: str, digest_char: str) -> PublishedImage:
    lock = constraint_lock(variant)
    backend_lock = VERL_BACKEND_LOCK if variant == "online-rl-verl-py313" else None
    return PublishedImage(
        name=name,
        repository=f"posttrain-kind-{variant}",
        digest="sha256:" + digest_char * 64,
        lock_digest=lock_digest(lock),
        constraint_lock=lock,
        backend_constraint_lock=backend_lock,
        backend_lock_digest=lock_digest(backend_lock) if backend_lock is not None else None,
        backend_runtime_identity=backend_runtime_identity(variant),
    )


def _render_all() -> str:
    return render_manifest(
        framework_version="9.9.9",
        default_prefix="registry.lan/carbonteq",
        base=PublishedImage(
            name="base",
            repository="posttrain-base",
            digest="sha256:" + "a" * 64,
            lock_digest=lock_digest(BASE_LOCK),
            constraint_lock=BASE_LOCK,
        ),
        kinds={
            variant: _image(f"kinds.{variant}", variant, str(index)) for index, variant in enumerate(RUNTIME_VARIANTS)
        },
    )


def test_rendered_manifest_parses_and_round_trips() -> None:
    document = tomllib.loads(_render_all())
    assert document["schema_version"] == 1
    assert document["framework_version"] == "9.9.9"
    assert document["default_prefix"] == "registry.lan/carbonteq"
    assert set(document["kinds"]) == set(RUNTIME_VARIANTS)


def test_release_check_uses_the_manifest_as_version_authority(tmp_path: Path) -> None:
    _version_repository(tmp_path)

    result = check_release(tmp_path)

    assert result.version == "0.2.5"
    assert result.package_count == 1
    assert result.internal_pin_count == 1


def test_runtime_lock_materializes_published_internal_wheel_receipts(tmp_path: Path) -> None:
    _version_repository(tmp_path)
    runtime = tmp_path / "packages/runtime-images/src/posttrain/runtime_images/containers/posttrain-job-kinds"
    (runtime / "profiles").mkdir(parents=True)
    (runtime / "profiles/supervised.txt").write_text("trl==1.9.2.post1\n", encoding="utf-8")
    (runtime / "locks").mkdir()
    lock = runtime / "locks/workspace.lock.txt"
    lock.write_text(
        "--index-url https://pypi.org/simple\n\n"
        "trl @ git+https://github.com/carbonteq-ai/trl.git@" + "a" * 40 + "\n"
        "    # via posttrain-train\n"
        "typer==0.25.1 \\\n"
        "    --hash=sha256:" + "b" * 64 + "\n",
        encoding="utf-8",
    )
    with (tmp_path / "uv.lock").open("a", encoding="utf-8") as handle:
        handle.write(
            "\n[[package]]\n"
            'name = "trl"\n'
            'version = "1.9.2.post1"\n'
            'source = { registry = "https://pypi.lan/carbonteq/stable/+simple/" }\n'
            'wheels = [{ url = "https://pypi.lan/carbonteq/stable/+f/abc/trl-1.9.2.post1-py3-none-any.whl", '
            'hash = "sha256:' + "c" * 64 + '" }]\n'
        )
    lock_dependencies(tmp_path)

    pending = check_release(tmp_path, allow_pending_runtime_lock=True)
    assert pending.runtime_lock_pending is True
    with pytest.raises(ValueError, match="lock-runtime-dependencies"):
        check_release(tmp_path)

    result = materialize_runtime_lock(tmp_path)

    assert result.changed is True
    assert result.packages == ("trl",)
    assert (
        "trl @ https://pypi.lan/carbonteq/stable/+f/abc/trl-1.9.2.post1-py3-none-any.whl#sha256=" + "c" * 64
    ) in lock.read_text(encoding="utf-8")
    assert check_release(tmp_path).runtime_lock_pending is False


def test_runtime_workspace_lock_exports_the_exact_uv_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _version_repository(tmp_path)
    runtime = tmp_path / "packages/runtime-images/src/posttrain/runtime_images/containers/posttrain-job-kinds"
    (runtime / "locks").mkdir(parents=True)
    lock = runtime / "locks/workspace.lock.txt"
    lock.write_text("old==0\n", encoding="utf-8")

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert command == [
            "uv",
            "export",
            "--all-packages",
            "--all-extras",
            "--locked",
            "--no-emit-workspace",
            "--no-dev",
            "--format",
            "requirements-txt",
            "--emit-index-url",
            "--no-header",
        ]
        assert kwargs["cwd"] == tmp_path.resolve()
        return subprocess.CompletedProcess(command, 0, stdout="boto3==1.43.66\n", stderr="")

    monkeypatch.setattr("posttrain_release.runtime_lock.subprocess.run", fake_run)
    result = export_runtime_workspace_lock(tmp_path)

    assert result.changed is True
    assert lock.read_text(encoding="utf-8") == (
        "# Generated from the repository's exact uv.lock. Do not hand edit.\n"
        "# uv export --all-packages --all-extras --locked --no-emit-workspace --no-dev --format requirements-txt --emit-index-url --no-header\n\n"
        "boto3==1.43.66\n"
    )
    assert export_runtime_workspace_lock(tmp_path, check=True).changed is False


def test_narrow_lock_rejects_a_dependency_missing_from_the_workspace_resolution() -> None:
    with pytest.raises(ValueError, match="'boto3'.*absent from workspace.lock"):
        _restrict_hashes_to_workspace("boto3==1.43.66\n", "botocore==1.43.66\n")


def test_runtime_lock_materializes_development_candidate_wheel_receipts(tmp_path: Path) -> None:
    _version_repository(tmp_path)
    runtime = tmp_path / "packages/runtime-images/src/posttrain/runtime_images/containers/posttrain-job-kinds"
    (runtime / "profiles").mkdir(parents=True)
    (runtime / "profiles/supervised.txt").write_text("trl==1.9.2.post10\n", encoding="utf-8")
    (runtime / "locks").mkdir()
    lock = runtime / "locks/workspace.lock.txt"
    lock.write_text("trl==1.9.2.post10\n", encoding="utf-8")
    with (tmp_path / "uv.lock").open("a", encoding="utf-8") as handle:
        handle.write(
            "\n[[package]]\n"
            'name = "trl"\n'
            'version = "1.9.2.post10"\n'
            'source = { registry = "https://pypi.lan/carbonteq/dev/+simple/" }\n'
            'wheels = [{ url = "https://pypi.lan/carbonteq/dev/+f/abc/trl-1.9.2.post10-py3-none-any.whl", '
            'hash = "sha256:' + "d" * 64 + '" }]\n'
        )

    result = materialize_runtime_lock(tmp_path)

    assert result.changed is True
    assert result.packages == ("trl",)
    assert (
        "trl @ https://pypi.lan/carbonteq/dev/+f/abc/trl-1.9.2.post10-py3-none-any.whl#sha256=" + "d" * 64
    ) in lock.read_text(encoding="utf-8")


def test_runtime_candidate_synchronizes_internal_profile_pin_from_dev_lock(tmp_path: Path) -> None:
    _version_repository(tmp_path)
    runtime = tmp_path / "packages/runtime-images/src/posttrain/runtime_images/containers/posttrain-job-kinds"
    (runtime / "profiles").mkdir(parents=True)
    profile = runtime / "profiles/common.txt"
    profile.write_text("carbonteq-trackio==0.31.5.post13\npydantic==2.13.4\n", encoding="utf-8")
    with (tmp_path / "uv.lock").open("a", encoding="utf-8") as handle:
        handle.write(
            "\n[[package]]\n"
            'name = "carbonteq-trackio"\n'
            'version = "0.31.5.post14.dev4"\n'
            'source = { registry = "https://pypi.lan/carbonteq/dev/+simple/" }\n'
            'wheels = [{ url = "https://pypi.lan/carbonteq/dev/+f/abc/trackio.whl", '
            'hash = "sha256:' + "c" * 64 + '" }]\n'
        )

    result = synchronize_runtime_profile_pins(tmp_path)

    assert result.packages == ("carbonteq-trackio",)
    assert result.changed_profiles == (profile,)
    assert profile.read_text(encoding="utf-8") == "carbonteq-trackio==0.31.5.post14.dev4\npydantic==2.13.4\n"


def test_pending_runtime_lock_allows_old_image_manifest_until_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _version_repository(tmp_path)
    runtime = tmp_path / "packages/runtime-images/src/posttrain/runtime_images/containers/posttrain-job-kinds"
    (runtime / "profiles").mkdir(parents=True)
    (runtime / "profiles/supervised.txt").write_text(
        "carbonteq-trackio==0.31.5.post12\ntrl==1.9.2.post1\n", encoding="utf-8"
    )
    (runtime / "locks").mkdir()
    (runtime / "locks/workspace.lock.txt").write_text(
        "carbonteq-trackio @ git+https://example.invalid/trackio@" + "a" * 40 + "\n", encoding="utf-8"
    )
    (runtime.parents[1] / "published.toml").write_text("placeholder\n", encoding="utf-8")
    with (tmp_path / "uv.lock").open("a", encoding="utf-8") as handle:
        handle.write(
            "\n[[package]]\n"
            'name = "carbonteq-trackio"\n'
            'version = "0.31.5.post12"\n'
            'source = { registry = "https://pypi.lan/carbonteq/stable/+simple/" }\n'
            'wheels = [{ url = "https://pypi.lan/carbonteq/stable/+f/abc/trackio.whl", '
            'hash = "sha256:' + "c" * 64 + '" }]\n'
        )
    lock_dependencies(tmp_path)
    versioning_lock_error = (
        "base: published image records constraint lock digest old, but the shipped lock hashes to new"
    )

    def fake_load_manifest(directory: Path, *, verify_locks: bool = True, verify_variants: bool = True) -> object:
        assert directory == runtime.parents[1]
        del verify_variants
        if verify_locks:
            raise ManifestError(versioning_lock_error)
        return object()

    monkeypatch.setattr(versioning, "load_manifest_from_directory", fake_load_manifest)
    pending = check_release(tmp_path, allow_pending_runtime_lock=True)
    assert pending.runtime_lock_pending is True


def test_pending_runtime_lock_allows_old_backend_identity_until_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _version_repository(tmp_path)
    runtime = tmp_path / "packages/runtime-images/src/posttrain/runtime_images/containers/posttrain-job-kinds"
    (runtime / "profiles").mkdir(parents=True)
    (runtime / "profiles/supervised.txt").write_text("trl==1.9.2.post10\n", encoding="utf-8")
    (runtime / "locks").mkdir()
    (runtime / "locks/workspace.lock.txt").write_text("trl==1.9.2.post9\n", encoding="utf-8")
    (runtime.parents[1] / "published.toml").write_text("placeholder\n", encoding="utf-8")
    with (tmp_path / "uv.lock").open("a", encoding="utf-8") as handle:
        handle.write(
            "\n[[package]]\n"
            'name = "trl"\n'
            'version = "1.9.2.post10"\n'
            'source = { registry = "https://pypi.lan/carbonteq/dev/+simple/" }\n'
            'wheels = [{ url = "https://pypi.lan/carbonteq/dev/+f/abc/trl.whl", '
            'hash = "sha256:' + "c" * 64 + '" }]\n'
        )
    lock_dependencies(tmp_path)

    calls: list[tuple[bool, bool]] = []

    def fake_load_manifest(directory: Path, *, verify_locks: bool = True, verify_variants: bool = True) -> object:
        assert directory == runtime.parents[1]
        calls.append((verify_locks, verify_variants))
        if verify_variants:
            raise ManifestError("kinds.online-rl-verl-py313: backend runtime identity differs from its shipped profile")
        return object()

    monkeypatch.setattr(versioning, "load_manifest_from_directory", fake_load_manifest)
    pending = check_release(tmp_path, allow_pending_runtime_lock=True)

    assert pending.runtime_lock_pending is True
    assert calls == [(True, True), (False, False)]
    with pytest.raises(ValueError, match="backend runtime identity differs"):
        check_release(tmp_path)


def test_release_check_ignores_a_virtual_root_but_checks_publishable_members(tmp_path: Path) -> None:
    _version_repository(tmp_path)
    member = tmp_path / "packages/train/pyproject.toml"
    member.write_text(
        member.read_text(encoding="utf-8").replace('version = "0.0.0"', 'version = "9.9.9"', 1),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=r"packages/train/pyproject[.]toml: source project[.]version is '9[.]9[.]9'",
    ):
        check_release(tmp_path)


def test_repository_audit_reports_legacy_root_ignore_and_documentation_findings(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text(".agents/\n", encoding="utf-8")
    (tmp_path / "README.md").write_text(
        "[maintained](docs/exists.md) [missing](docs/missing.md) [outside](../outside.md)\n```markdown\n[example](docs/example.md)\n```\n",
        encoding="utf-8",
    )
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "exists.md").write_text("present\n", encoding="utf-8")
    (tmp_path / ".agents").mkdir()
    (tmp_path / ".agents" / "old-plan.md").write_text("legacy\n", encoding="utf-8")

    report = evaluate_repository(
        repository_root=tmp_path,
        root_entries=("README.md", "docs", ".agents"),
        tracked_ignored_paths=(Path(".agents/old-plan.md"),),
        markdown_documents={
            Path("README.md"): (tmp_path / "README.md").read_text(encoding="utf-8"),
        },
    )

    assert report.unreviewed_root_entries == (".agents",)
    assert report.tracked_ignored_paths == (Path(".agents/old-plan.md"),)
    assert [(link.source, link.target) for link in report.broken_markdown_links] == [
        (Path("README.md"), "../outside.md"),
        (Path("README.md"), "docs/missing.md"),
    ]
    assert "repository ownership audit (report-only)" in report.render()


def test_repository_audit_uses_git_ignore_rules_for_tracked_files(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text(".agents/\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("clean\n", encoding="utf-8")
    (tmp_path / ".agents").mkdir()
    (tmp_path / ".agents" / "old-plan.md").write_text("legacy\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "-f", ".agents/old-plan.md"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", ".gitignore", "README.md"], check=True)

    report = inspect_repository(tmp_path)

    assert report.tracked_ignored_paths == (Path(".agents/old-plan.md"),)
    assert report.unreviewed_root_entries == (".agents",)


def test_repository_check_command_is_explicitly_report_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "README.md").write_text("[missing](missing.md)\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "README.md"], check=True)

    assert main(["repository-check", "--repository-root", str(tmp_path), "--report-only"]) == 0

    output = capsys.readouterr().out
    assert "repository ownership audit (report-only)" in output
    assert "broken local Markdown links: 1" in output


def test_release_check_names_a_drifted_internal_pin(tmp_path: Path) -> None:
    _version_repository(tmp_path)
    pyproject = tmp_path / "packages/train/pyproject.toml"
    pyproject.write_text(
        pyproject.read_text(encoding="utf-8").replace("posttrain-common", "posttrain-common==0.2.4", 1),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"source dependency 'posttrain-common==0[.]2[.]4' contains a release pin"):
        check_release(tmp_path)


def test_prepare_changes_only_the_authored_manifest(tmp_path: Path) -> None:
    _version_repository(tmp_path)
    source_metadata = (tmp_path / "packages/train/pyproject.toml").read_text(encoding="utf-8")

    result = prepare_release(tmp_path, "0.3.0")

    assert result.version == "0.3.0"
    assert (tmp_path / "packages/train/pyproject.toml").read_text(encoding="utf-8") == source_metadata


def test_prepare_allows_candidate_runtime_materialization_to_remain_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _version_repository(tmp_path)
    observed: dict[str, object] = {}

    def fake_check_release(repository_root: Path, *, allow_pending_runtime_lock: bool = False) -> object:
        observed["root"] = repository_root
        observed["allow_pending"] = allow_pending_runtime_lock
        return object()

    monkeypatch.setattr(versioning, "check_release", fake_check_release)

    prepare_release(tmp_path, "0.3.0")

    assert observed == {"root": tmp_path.resolve(), "allow_pending": True}


def test_stage_expands_static_wheel_metadata_without_touching_source(tmp_path: Path) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "staged"
    _version_repository(source, version="0.3.0")

    result = stage_release(source, destination)

    source_text = (source / "packages/train/pyproject.toml").read_text(encoding="utf-8")
    staged_text = (destination / "packages/train/pyproject.toml").read_text(encoding="utf-8")
    assert result.package_count == 1
    assert 'version = "0.0.0"' in source_text
    assert 'version = "0.3.0"' in staged_text
    assert '"posttrain-common==0.3.0"' in staged_text
    assert 'version = "0.0.0"' in (source / "uv.lock").read_text(encoding="utf-8")
    assert 'version = "0.3.0"' in (destination / "uv.lock").read_text(encoding="utf-8")


def test_stage_uses_committed_source_and_excludes_runner_state(tmp_path: Path) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "staged"
    _version_repository(source, version="0.3.0")
    (source / ".posttrain/state").mkdir(parents=True)
    (source / ".posttrain/state" / "stale.json").write_text("stale", encoding="utf-8")
    (source / ".venv").mkdir()
    (source / ".venv" / "generated.txt").write_text("generated", encoding="utf-8")
    subprocess.run(["git", "-C", str(source), "init", "--quiet"], check=True)
    subprocess.run(["git", "-C", str(source), "config", "user.email", "test@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(source), "config", "user.name", "Release Test"], check=True)
    subprocess.run(["git", "-C", str(source), "add", "release", "pyproject.toml", "packages", "uv.lock"], check=True)
    subprocess.run(["git", "-C", str(source), "commit", "--quiet", "-m", "fixture"], check=True)

    stage_release(source, destination)

    assert not (destination / ".posttrain/state/stale.json").exists()
    assert not (destination / ".venv/generated.txt").exists()
    assert (destination / "packages/train/pyproject.toml").is_file()


def test_distribution_builder_overlays_generated_runtime_manifest() -> None:
    repository_root = Path(__file__).resolve().parents[_REPOSITORY_ROOT_DEPTH]
    builder = (repository_root / "scripts/release/build-python-distributions").read_text(encoding="utf-8")
    assert "generated_image_manifest=" in builder
    assert "staged_image_manifest=" in builder
    assert 'cp "${generated_image_manifest}" "${staged_image_manifest}"' in builder


def test_stage_can_render_an_rc_without_changing_the_authored_target(tmp_path: Path) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "staged"
    _version_repository(source, version="0.3.1")

    result = stage_release(source, destination, version="0.3.1rc2")

    assert result.version == "0.3.1rc2"
    assert 'version = "0.3.1"' in (source / "release/manifest.toml").read_text(encoding="utf-8")
    assert 'version = "0.3.1rc2"' in (destination / "packages/train/pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.3.1rc2"' in (destination / "uv.lock").read_text(encoding="utf-8")


def test_stage_rejects_an_override_outside_the_authored_release_line(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _version_repository(source, version="0.3.1")

    with pytest.raises(ValueError, match="must be a release candidate of 0.3.1"):
        stage_release(source, tmp_path / "staged", version="0.3.2rc1")


def test_next_candidate_version_skips_every_immutable_rc_already_on_the_index() -> None:
    assert (
        next_candidate_version(
            "0.3.1",
            (
                "posttrain-0.3.1rc1-py3-none-any.whl",
                "posttrain-0.3.1rc3.tar.gz",
                "unrelated-0.3.1rc2-py3-none-any.whl",
            ),
        )
        == "0.3.1rc2"
    )


def test_distribution_receipt_binds_wheel_sdist_lock_and_image_manifest(tmp_path: Path) -> None:
    distributions = tmp_path / "dist"
    distributions.mkdir()
    wheel = distributions / "posttrain_widget-0.3.1rc2-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            "posttrain_widget-0.3.1rc2.dist-info/METADATA",
            "Metadata-Version: 2.3\nName: posttrain-widget\nVersion: 0.3.1rc2\n",
        )
    (distributions / "posttrain_widget-0.3.1rc2.tar.gz").write_bytes(b"sdist")
    uv_lock = tmp_path / "uv.lock"
    uv_lock.write_text("lock\n", encoding="utf-8")
    image_manifest = tmp_path / "published.toml"
    image_manifest.write_text("schema_version = 1\n", encoding="utf-8")

    receipt = create_distribution_receipt(
        distributions,
        version="0.3.1rc2",
        revision="a" * 40,
        uv_lock=uv_lock,
        image_manifest=image_manifest,
    )
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(__import__("json").dumps(receipt), encoding="utf-8")

    verified = verify_distribution_receipt(receipt_path, distributions)
    assert verified["packages"] == ["posttrain-widget"]
    artifacts = verified["artifacts"]
    assert isinstance(artifacts, list)
    assert len(artifacts) == 2


def test_readiness_receipt_binds_the_exact_source_tree_and_selected_forks(tmp_path: Path) -> None:
    repository_root = Path(__file__).resolve().parents[_REPOSITORY_ROOT_DEPTH]
    checks = [{"name": name, "status": "success", "duration_seconds": 0.0} for name in required_check_names()]
    receipt = create_readiness_receipt(repository_root, checks=checks, runtime_lock_pending=False)
    receipt_path = tmp_path / "readiness.json"
    write_readiness_receipt(receipt, receipt_path)

    verified = verify_readiness_receipt(receipt_path, repository_root)

    assert verified["schema"] == "posttrain.release-readiness.v2"
    assert verified["fork_ledger"] == receipt["fork_ledger"]
    fork_ledger = verified["fork_ledger"]
    assert isinstance(fork_ledger, dict)
    entries = fork_ledger["entries"]
    assert isinstance(entries, list)
    assert {entry["id"] for entry in entries if isinstance(entry, dict)} == {
        "carbonteq-trackio",
        "trl",
        "carbonteq-renderers",
        "causal-conv1d",
        "verl",
        "vllm",
        "vllm-workspace",
        "dstack",
    }

    receipt["source_tree"] = "0" * 40
    write_readiness_receipt(receipt, receipt_path)
    with pytest.raises(ValueError, match="source_tree"):
        verify_readiness_receipt(receipt_path, repository_root)


def test_fork_ledger_cross_checks_direct_runtime_environment_and_service_boundaries() -> None:
    repository_root = Path(__file__).resolve().parents[_REPOSITORY_ROOT_DEPTH]

    entries = {entry.id: entry for entry in load_fork_ledger(repository_root)}

    assert entries["carbonteq-trackio"].version == "0.31.5.post14.dev36"
    assert entries["trl"].revision == "ac42db9a8f8a5283f4b02c17c78dbd75c0cd1f60"
    assert entries["verl"].release_tag == "carbonteq-v0.10.0.post1"
    assert entries["causal-conv1d"].revision == "d44a4a845fdfb88b582909c08e2f0dc899ed8fc0"
    assert entries["causal-conv1d"].artifacts == {
        "wheel_sha256": "d887d4a450147d3c46540006d28840d970631c924683df4222fb40c25e2d5beb",
        "wheel_filename": "causal_conv1d-1.7.0+cu130torch2.14-cp313-cp313-linux_x86_64.whl",
    }
    # The veRL kind overlays the same vLLM fork release as the workspace.
    assert entries["vllm"].release_tag == entries["vllm-workspace"].release_tag == "carbonteq-v0.35.0.post1"
    assert entries["vllm"].revision == entries["vllm-workspace"].revision
    assert entries["vllm"].artifacts == entries["vllm-workspace"].artifacts
    assert entries["vllm"].version == "0.35.0.post1"
    assert entries["vllm-workspace"].version == "0.35.0.post1"
    assert entries["vllm-workspace"].revision == "e7fc2e7b193c4d8d83f9d68e72ee735a28f7a862"
    assert entries["vllm-workspace"].artifacts == {
        "source_archive_sha256": "7fd1c9686e3f0c5684fce1012f934c0b0a6a4412670e7379437c9efe957b1e9c",
        "binary_base_wheel_sha256": "c1d271311e83a8272ef2b596f28f1145599dde26acdcc38046bb306fc762475b",
    }
    assert entries["dstack"].required is False
    assert entries["dstack"].deployed_image and "@sha256:" in entries["dstack"].deployed_image
    assert render_fork_ledger(repository_root)["schema"] == "posttrain.fork-ledger.v1"


def _fork_ledger_inputs(tmp_path: Path) -> Path:
    source = Path(__file__).resolve().parents[_REPOSITORY_ROOT_DEPTH]
    for relative in (
        "release/forks.toml",
        "packages/tracking-trackio/pyproject.toml",
        "packages/train/pyproject.toml",
        "packages/serve/pyproject.toml",
        "packages/runtime-images/src/posttrain/runtime_images/containers/posttrain-job-kinds/Dockerfile.vllm",
        "packages/runtime-images/src/posttrain/runtime_images/containers/posttrain-job-kinds/verl-py313/profile.toml",
    ):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, target)
    return tmp_path


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            'wheel-filename = "causal_conv1d-1.7.0+cu130torch2.14-cp313-cp313-linux_x86_64.whl"',
            'wheel-filename = "causal_conv1d-1.7.0+cu130torch2.14-cp313-cp313-linux_x86_64.whl"\n'
            'sdist-sha256 = "' + "0" * 64 + '"',
            "wheel-only fork release and must not record an sdist",
        ),
        (
            'wheel-filename = "causal_conv1d-1.7.0+cu130torch2.14-cp313-cp313-linux_x86_64.whl"',
            'wheel-filename = "causal_conv1d-1.6.0-cp313-cp313-linux_x86_64.whl"',
            "does not name version",
        ),
        (
            '"causal-conv1d==1.7.0+cu130torch2.14; sys_platform',
            '"causal-conv1d==1.6.0; sys_platform',
            "does not select causal-conv1d==1.7.0+cu130torch2.14",
        ),
    ],
)
def test_fork_ledger_checks_a_wheel_only_fork_release(tmp_path: Path, old: str, new: str, message: str) -> None:
    root = _fork_ledger_inputs(tmp_path)
    train = root / "packages/train/pyproject.toml"
    text = train.read_text(encoding="utf-8")
    assert old in text
    train.write_text(text.replace(old, new), encoding="utf-8")

    with pytest.raises(ValueError, match=re.escape(message)):
        load_fork_ledger(root)


_SERVE = "packages/serve/pyproject.toml"
_TRAIN = "packages/train/pyproject.toml"
_VLLM_DOCKERFILE = "packages/runtime-images/src/posttrain/runtime_images/containers/posttrain-job-kinds/Dockerfile.vllm"
_VLLM_REVISION = "e7fc2e7b193c4d8d83f9d68e72ee735a28f7a862"


@pytest.mark.parametrize(
    ("relative", "old", "new", "message"),
    [
        (
            _SERVE,
            'release-tag = "carbonteq-v0.35.0.post1"',
            'release-tag = "carbonteq-v0.35.0"',
            "does not match version",
        ),
        (
            _TRAIN,
            f"vllm.git@{_VLLM_REVISION}",
            "vllm.git@" + "1" * 40,
            f"{_TRAIN} does not select",
        ),
        (
            _VLLM_DOCKERFILE,
            'ARG VLLM_BINARY_WHEEL_SHA256="c1d27131',
            'ARG VLLM_BINARY_WHEEL_SHA256="d1d27131',
            "does not install the recorded vLLM ABI wheel",
        ),
        (
            _VLLM_DOCKERFILE,
            'ARG VLLM_RUNTIME_VERSION="0.35.0.post1+precompiled"',
            'ARG VLLM_RUNTIME_VERSION="0.35.0+precompiled"',
            "runtime version does not match vLLM 0.35.0.post1",
        ),
    ],
)
def test_fork_ledger_cross_checks_the_workspace_vllm_fork(
    tmp_path: Path, relative: str, old: str, new: str, message: str
) -> None:
    root = _fork_ledger_inputs(tmp_path)
    path = root / relative
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")

    with pytest.raises(ValueError, match=re.escape(message)):
        load_fork_ledger(root)


def test_readiness_runs_the_fixed_deterministic_check_set(monkeypatch: pytest.MonkeyPatch) -> None:
    repository_root = Path(__file__).resolve().parents[_REPOSITORY_ROOT_DEPTH]
    monkeypatch.setattr(
        "posttrain_release.readiness.check_release",
        lambda _root, allow_pending_runtime_lock: type("Result", (), {"runtime_lock_pending": False})(),
    )
    calls: list[tuple[str, ...]] = []

    def runner(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(tuple(command))
        return subprocess.CompletedProcess(command, 0, "", "")

    receipt = run_readiness(repository_root, allow_pending_runtime_lock=False, runner=runner)

    assert [command[0] for command in calls] == ["pytest", "ruff", "ruff", "pyright", "lint-imports"]
    checks = receipt["checks"]
    assert isinstance(checks, list)
    assert [item["name"] for item in checks if isinstance(item, dict)] == list(required_check_names())


def test_promotion_receipt_binds_candidate_bytes_to_the_merged_tree(tmp_path: Path) -> None:
    receipt_path = tmp_path / "candidate.json"
    receipt_path.write_text(
        json.dumps(
            {
                "schema": "posttrain.python-release-receipt.v1",
                "version": "0.3.8rc2",
                "packages": ["posttrain"],
                "image_manifest_sha256": "e" * 64,
            }
        ),
        encoding="utf-8",
    )
    final_receipt = tmp_path / "final.json"
    final_receipt.write_text(
        json.dumps(
            {
                "schema": "posttrain.python-release-receipt.v1",
                "version": "0.3.8",
                "packages": ["posttrain"],
                "image_manifest_sha256": "e" * 64,
            }
        ),
        encoding="utf-8",
    )

    receipt = create_promotion_receipt(
        receipt_path,
        final_receipt=final_receipt,
        target_version="0.3.8",
        candidate_run_id="123456",
        candidate_source_sha="a" * 40,
        candidate_source_tree="b" * 40,
        merged_sha="c" * 40,
        merged_tree="d" * 40,
    )

    assert receipt["version"] == "0.3.8"
    assert receipt["candidate_version"] == "0.3.8rc2"
    assert receipt["candidate_run_id"] == "123456"
    assert receipt["candidate_receipt_sha256"] == __import__("hashlib").sha256(receipt_path.read_bytes()).hexdigest()


def test_promotion_receipt_rejects_non_rc_or_different_materialization(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate.json"
    final = tmp_path / "final.json"
    common = {
        "schema": "posttrain.python-release-receipt.v1",
        "packages": ["posttrain"],
        "image_manifest_sha256": "a" * 64,
    }
    candidate.write_text(json.dumps({**common, "version": "0.4.0"}), encoding="utf-8")
    final.write_text(json.dumps({**common, "version": "0.4.0"}), encoding="utf-8")

    with pytest.raises(ValueError, match="is not an RC"):
        create_promotion_receipt(
            candidate,
            final_receipt=final,
            target_version="0.4.0",
            candidate_run_id="1",
            candidate_source_sha="a" * 40,
            candidate_source_tree="b" * 40,
            merged_sha="c" * 40,
            merged_tree="d" * 40,
        )

    candidate.write_text(json.dumps({**common, "version": "0.4.0rc1"}), encoding="utf-8")
    final.write_text(
        json.dumps({**common, "version": "0.4.0", "image_manifest_sha256": "b" * 64}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="runtime image manifests differ"):
        create_promotion_receipt(
            candidate,
            final_receipt=final,
            target_version="0.4.0",
            candidate_run_id="1",
            candidate_source_sha="a" * 40,
            candidate_source_tree="b" * 40,
            merged_sha="c" * 40,
            merged_tree="d" * 40,
        )


def test_candidate_builds_an_rc_and_final_rebuilds_the_accepted_materialization() -> None:
    repository_root = Path(__file__).resolve().parents[_REPOSITORY_ROOT_DEPTH]
    candidate = (repository_root / ".github/workflows/release-candidate.yml").read_text(encoding="utf-8")
    final = (repository_root / ".github/workflows/release.yml").read_text(encoding="utf-8")

    assert "scripts/release/build-python-distributions" in candidate
    assert "candidate-version" in candidate
    assert "Allocate the next immutable release candidate" in candidate
    assert "PYPI_STABLE_SIMPLE" in candidate
    assert "already immutable in stable" in candidate
    assert "retire_failed_candidate_run_id:" not in candidate
    assert "candidate-retirement-check" not in candidate
    assert "scripts/release/build-python-distributions" in final
    assert "Build final-version Python artifacts from the accepted materialization" in final
    assert "Verify the accepted RC remains intact in development" in final
    builder = (repository_root / "scripts/release/build-python-distributions").read_text(encoding="utf-8")
    assert "uv build" in builder
    assert "--all-packages" in builder
    assert "--no-sources" in builder
    assert "--python 3.13" in builder
    assert 'build_cache_dir="${UV_CACHE_DIR:-$build_cache_dir}"' in builder
    assert 'UV_CACHE_DIR="$build_cache_dir"' in builder
    assert "check_args+=(--allow-pending-runtime-lock)" in builder
    assert 'if [[ -n "${materialization_dir}" ]]' in builder
    assert "uv build environments/" not in candidate
    assert 'generated_runtime_locks="${repository_root}/packages/runtime-images' in builder
    assert 'cp -a "${generated_runtime_locks}/." "${staged_runtime_locks}/"' in builder
    assert 'cd "$output_dir"' in builder
    assert 'sha256sum "$(basename "$tarball")" > release-SHA256SUMS' in builder


def _candidate_receipt(path: Path, *, revision: str, packages: list[str] | None = None) -> dict[str, object]:
    selected = packages or ["posttrain", "posttrain-lab"]
    artifacts = []
    for package in selected:
        distribution = package.replace("-", "_")
        artifacts.extend(
            [
                {"filename": f"{distribution}-0.3.17-py3-none-any.whl", "sha256": "a" * 64, "size": 1},
                {"filename": f"{distribution}-0.3.17.tar.gz", "sha256": "b" * 64, "size": 1},
            ]
        )
    receipt: dict[str, object] = {
        "schema": "posttrain.python-release-receipt.v1",
        "version": "0.3.17",
        "revision": revision,
        "packages": selected,
        "artifacts": artifacts,
    }
    path.write_text(json.dumps(receipt), encoding="utf-8")
    return receipt


def test_failed_candidate_retirement_requires_exact_dev_and_empty_stable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import posttrain_release.retirement as retirement

    failed_path = tmp_path / "failed.json"
    replacement_path = tmp_path / "replacement.json"
    failed = _candidate_receipt(failed_path, revision="a" * 40)
    _candidate_receipt(replacement_path, revision="b" * 40)
    expected = {
        "posttrain": ["posttrain-0.3.17-py3-none-any.whl", "posttrain-0.3.17.tar.gz"],
        "posttrain-lab": ["posttrain_lab-0.3.17-py3-none-any.whl", "posttrain_lab-0.3.17.tar.gz"],
    }
    monkeypatch.setattr(retirement, "verify_index_receipt", lambda *_args: None)
    monkeypatch.setattr(
        retirement,
        "index_version_artifacts",
        lambda _receipt, url: expected if url == "https://dev/+simple/" else {key: [] for key in expected},
    )

    preflight = create_retirement_preflight(
        failed_path,
        replacement_path,
        failed_run_id="31833287598",
        development_simple_url="https://dev/+simple/",
        stable_simple_url="https://stable/+simple/",
    )

    assert preflight["status"] == "verified-for-deletion"
    assert preflight["packages"] == failed["packages"]
    assert preflight["failed_run_id"] == "31833287598"


def test_failed_candidate_retirement_rejects_any_stable_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import posttrain_release.retirement as retirement

    failed_path = tmp_path / "failed.json"
    replacement_path = tmp_path / "replacement.json"
    _candidate_receipt(failed_path, revision="a" * 40)
    _candidate_receipt(replacement_path, revision="b" * 40)
    expected = {
        "posttrain": ["posttrain-0.3.17-py3-none-any.whl", "posttrain-0.3.17.tar.gz"],
        "posttrain-lab": ["posttrain_lab-0.3.17-py3-none-any.whl", "posttrain_lab-0.3.17.tar.gz"],
    }
    monkeypatch.setattr(retirement, "verify_index_receipt", lambda *_args: None)
    monkeypatch.setattr(retirement, "index_version_artifacts", lambda *_args: expected)

    with pytest.raises(ValueError, match="already exists in stable"):
        create_retirement_preflight(
            failed_path,
            replacement_path,
            failed_run_id="31833287598",
            development_simple_url="https://dev/+simple/",
            stable_simple_url="https://stable/+simple/",
        )


def test_failed_candidate_retirement_completion_binds_preflight_and_proves_absence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import posttrain_release.retirement as retirement

    failed_path = tmp_path / "failed.json"
    replacement_path = tmp_path / "replacement.json"
    _candidate_receipt(failed_path, revision="a" * 40)
    _candidate_receipt(replacement_path, revision="b" * 40)
    empty = {"posttrain": [], "posttrain-lab": []}
    expected = {
        "posttrain": ["posttrain-0.3.17-py3-none-any.whl", "posttrain-0.3.17.tar.gz"],
        "posttrain-lab": ["posttrain_lab-0.3.17-py3-none-any.whl", "posttrain_lab-0.3.17.tar.gz"],
    }
    monkeypatch.setattr(retirement, "verify_index_receipt", lambda *_args: None)
    monkeypatch.setattr(
        retirement,
        "index_version_artifacts",
        lambda _receipt, url: expected if url == "https://dev/+simple/" else empty,
    )
    preflight = create_retirement_preflight(
        failed_path,
        replacement_path,
        failed_run_id="31833287598",
        development_simple_url="https://dev/+simple/",
        stable_simple_url="https://stable/+simple/",
    )
    preflight_path = tmp_path / "preflight.json"
    preflight_path.write_text(json.dumps(preflight), encoding="utf-8")
    monkeypatch.setattr(retirement, "index_version_artifacts", lambda *_args: empty)

    completed = create_retirement_completion(
        failed_path,
        replacement_path,
        preflight_path,
        development_simple_url="https://dev/+simple/",
        stable_simple_url="https://stable/+simple/",
    )

    assert completed["status"] == "retired"
    assert completed["failed_run_id"] == "31833287598"
    assert completed["preflight_sha256"]


def test_protected_release_workflows_keep_the_build_and_qualification_boundaries() -> None:
    repository_root = Path(__file__).resolve().parents[_REPOSITORY_ROOT_DEPTH]
    candidate = (repository_root / ".github/workflows/release-candidate.yml").read_text(encoding="utf-8")
    final = (repository_root / ".github/workflows/release.yml").read_text(encoding="utf-8")
    quality = (repository_root / ".github/workflows/quality.yml").read_text(encoding="utf-8")

    assert "allow_pending_runtime_lock:" in quality
    assert "default: false" in quality
    assert "inputs.allow_pending_runtime_lock || false" in quality
    assert '"${GITHUB_EVENT_NAME}" = "push" && "${GITHUB_REF_NAME}" = "main"' in quality
    assert "--allow-pending-runtime-lock" in quality

    for workflow in (candidate,):
        assert "runs-on: [self-hosted, linux, x64, lan-release]" in workflow
        assert "uv pip install" in workflow
        assert '--index-url "${PYPI_DEV_SIMPLE}"' in workflow
        assert "runtime images verify" in workflow
        assert 'XDG_CONFIG_HOME="${image_verify_config}"' in workflow
        assert "printf 'POSTTRAIN_REGISTRY=%s\\n'" in workflow
        assert "trap 'rm -f \"${image_verify_env}\"' EXIT" in workflow
        assert "Prepare release evidence directory" in workflow
        assert "posttrain[dstack,trackio]==" in workflow
        assert "posttrain-lab==" in workflow
        assert "if-no-files-found: error" in workflow
        assert "include-hidden-files: true" in workflow

    assert "--no-cache" in candidate

    assert "posttrain-release candidate-version" in candidate
    assert "preflight:" in candidate
    assert "runs-on: ubuntu-latest" in candidate
    assert 'test "${GITHUB_REF_NAME}" = "${SOURCE_REF}"' in candidate
    assert '[[ "${SOURCE_REF}" = codex/* ]]' in candidate
    assert "git check-ref-format --branch" in candidate
    assert "needs: preflight" in candidate
    assert "QUALITY_RUN_ID: ${{ needs.preflight.outputs.quality_run_id }}" in candidate
    assert "Allocate the next immutable release candidate" in candidate
    # A release candidate builds, verifies and publishes; it runs no GPU job and
    # records nothing in a lab tracking project.
    assert "job run" not in candidate
    assert "dstack-capacity" not in candidate
    assert "run_gpu_qualification" not in candidate
    assert "dstack-capacity" not in final
    assert "posttrain-release readiness-check" in candidate
    assert "posttrain-readiness" in candidate
    assert "QUALITY_RUN_ID" in candidate
    assert "posttrain-release lock-runtime-dependencies" in candidate
    assert "--project tools/quantization" in candidate
    assert (
        "--output-file "
        "packages/runtime-images/src/posttrain/runtime_images/containers/"
        "posttrain-job-kinds/locks/transform.lock.txt"
    ) in candidate
    assert "posttrain-release materialization-create" in candidate
    assert ".release/materialization/**" in candidate
    assert 'authored_framework_version="$(sed -n' in candidate
    assert "posttrain-release images plan" in candidate
    assert ".release/runtime-image-plan.json" in candidate
    assert "            .release/runtime-image-plan.json" in candidate
    assert "jq -e '.blocked == false'" in candidate
    assert "git diff --quiet origin/main...HEAD -- containers packages/runtime-images" not in candidate
    assert "/usr/local/share/ca-certificates/carbonteq-local-ai-caddy.crt" in candidate
    assert "--trust-bundle /etc/ssl/certs/ca-certificates.crt" not in candidate
    assert '--framework-version "${authored_framework_version}"' in candidate
    assert candidate.index("Publish planned runtime images") < candidate.index("Build and hash the Python wheelhouse")
    assert "for attempt in $(seq 1 120)" in candidate
    assert (
        'select(.headSha == $sha and (.event == "push" or .event == "pull_request" or .event == "workflow_dispatch"))'
        in candidate
    )
    assert 'git ls-remote --exit-code origin "refs/tags/v${POSTTRAIN_RELEASE_VERSION}"' in final
    assert 'uv publish --publish-url "${PYPI_STABLE_UPLOAD}"' in final
    assert "exact final bytes are already present in the stable index" in final
    assert final.index("exact final bytes are already present in the stable index") < final.index("uv publish")
    assert final.index("Capture bounded cache evidence") < final.index("Tag and create the GitHub release last")
    assert final.index("Retain final receipt and cache evidence") < final.index(
        "Tag and create the GitHub release last"
    )
    assert "for attempt in $(seq 1 120)" not in final
    assert "Verify the merge target" in final
    assert "Verify the accepted RC remains intact in development" in final
    assert "scripts/release/build-python-distributions" in final
    assert "Run the final packed GPU canary through dstack" not in final
    assert "Prove a clean index-only consumer install" not in final
    assert "Verify committed runtime image digests in the private registry" not in final

    assert "candidate_run_id:" in final
    assert "Verify the final source and lock" in final
    assert "uv sync --all-packages --group dev --python 3.13 --locked" in final
    assert "uv run --no-sync ruff check ." not in final
    assert "uv run --no-sync pytest" not in final
    assert "Restore the accepted candidate runtime image manifest" in final
    assert '"repos/${GITHUB_REPOSITORY}/commits/${candidate_sha}"' in final
    assert "--jq '.commit.tree.sha'" in final
    assert 'release_tree="$(git rev-parse "${RELEASE_SOURCE_SHA}^{tree}")"' in final
    assert 'if [[ "${candidate_tree}" = "${release_tree}" ]]; then' in final
    assert "Ancestry alone is insufficient" in final
    assert 'candidate_ref="refs/remotes/origin/release-candidate-${CANDIDATE_RUN_ID}"' in final
    assert 'git fetch --no-tags origin "${candidate_sha}:${candidate_ref}"' in final
    assert 'test "$(git rev-parse "${candidate_ref}")" = "${candidate_sha}"' in final
    assert final.count('candidate_artifact="$(gh api') == 1
    assert 'git diff --name-only "${candidate_sha}" "${RELEASE_SOURCE_SHA}"' in final
    assert 'release_tag_sha="${candidate_sha}"' not in final
    assert 'echo "RELEASE_TAG_SHA=${RELEASE_SOURCE_SHA}" >> "$GITHUB_ENV"' in final
    assert 'echo "RELEASE_TAG_SHA=${MERGED_SHA}" >> "$GITHUB_ENV"' in final
    assert 'test "$(git rev-parse "v${POSTTRAIN_RELEASE_VERSION}^{}")" = "${RELEASE_TAG_SHA}"' in final
    assert ".github/*|apps/release/tests/*|docs/plan/*|docs/publishing.md" in final
    assert "packages/runtime-images/src/posttrain/runtime_images/published.toml) ;;" in final
    assert ("packages/runtime-images/src/posttrain/runtime_images/containers/posttrain-job-kinds/locks/*) ;;") in final
    assert "candidate build inputs changed:" in final
    assert "Prove a clean stable-index consumer install" in final
    assert "Verify required maintained forks are stable" in final
    assert "posttrain-release fork-index-check" in final
    assert final.index("Verify required maintained forks are stable") < final.index(
        "Publish the final version only to the stable index"
    )
    assert '[[ "${candidate_version}" =~ ^${release_version' in final
    assert "rc[1-9][0-9]*$ ]]" in final
    assert 'test "$(jq -r \'.source_sha // empty\' "${candidate_readiness}")" = "${candidate_sha}"' in final
    assert 'test "$(jq -r \'.source_tree // empty\' "${candidate_readiness}")" = "${candidate_tree}"' in final
    assert "posttrain-release materialization-check" in final
    assert 'cp -a "${candidate_materialization}" .release/materialization' in final
    assert "committed runtime image manifest differs from the accepted candidate" not in final
    assert "candidate_manifest" not in final
    assert "candidate_runtime_locks" not in final
    assert "committed runtime locks differ from the accepted candidate" not in final
    assert 'candidate_checksums="$(find .release/candidate -type f -name release-SHA256SUMS -print -quit)"' in final
    assert 'cp "${candidate_checksums}" .release/candidate-SHA256SUMS' in final
    assert 'gh release upload "v${POSTTRAIN_RELEASE_VERSION}" "${release_assets[@]}" --clobber' in final
    assert "resume_from_run_id" in final
    assert 'gh run view "${RESUME_FROM_RUN_ID}"' in final
    assert "workflowName // empty" in final
    assert "conclusion // empty" in final
    assert "success|failure" in final
    assert "release resume source must be a completed success or failure" in final
    assert "gh run download" in final
    assert 'cp -a "${receipt_root}/." .release/' in final
    assert 'git merge-base --is-ancestor "${source_sha}"' in final
    assert 'git tag -a "v${POSTTRAIN_RELEASE_VERSION}" "${RELEASE_TAG_SHA}"' in final
    assert "Build final-version Python artifacts from the accepted materialization" in final
    assert "receipt-check .release/python-release-receipt.json" in final


def test_retained_fork_candidates_use_development_before_server_side_promotion() -> None:
    root = Path(__file__).resolve().parents[_REPOSITORY_ROOT_DEPTH]
    for filename, package in (
        ("publish-trl-internal.yml", "trl"),
        ("publish-verl-internal.yml", "verl"),
        ("publish-trackio-internal.yml", "carbonteq-trackio"),
        ("publish-renderers-internal.yml", "carbonteq-renderers"),
        ("publish-causal-conv1d-internal.yml", "causal-conv1d"),
    ):
        workflow = (root / ".github/workflows" / filename).read_text(encoding="utf-8")
        assert "https://pypi.lan/carbonteq/dev/" in workflow
        assert "https://pypi.lan/carbonteq/dev/+simple/" in workflow
        assert "https://pypi.lan/carbonteq/stable/" not in workflow
        assert "Publish exact bytes to the development index" in workflow
        assert "../../+f/" in workflow
        assert "from urllib.parse import urljoin" in workflow
        assert "uv pip download" not in workflow
        assert package in workflow

    promotion = (root / ".github/workflows/promote-retained-fork-candidate.yml").read_text(encoding="utf-8")
    assert "type: choice" in promotion
    assert "carbonteq-ai/trl" in promotion
    assert "carbonteq-ai/verl" in promotion
    assert "carbonteq-ai/trackio" in promotion
    assert "carbonteq-ai/renderers" in promotion
    assert "carbonteq-ai/causal-conv1d" in promotion
    assert "          - causal-conv1d" in promotion
    assert "is a wheel-only fork release; leave sdist_sha256 empty" in promotion
    assert "retains a source distribution; sdist_sha256 is required" in promotion
    assert 'wheel_filename="${filename_prefix}-${version}-cp313-cp313-linux_x86_64.whl"' in promotion
    assert "stable holds only part of" in promotion
    assert '"${DEVPI_CLIENT}" push -y "${PACKAGE}==${VERSION}" carbonteq/stable' in promotion
    assert "DEVPI_CLIENT: /opt/posttrain-dstack-client/bin/devpi" in promotion
    assert "REQUESTS_CA_BUNDLE: /etc/ssl/certs/ca-certificates.crt" in promotion
    assert "/var/lib/github-runner/.local/bin/devpi" not in promotion
    assert "uv tool install devpi-client" not in promotion
    assert "Verify stable readback is byte-identical" in promotion
    assert promotion.count("from urllib.parse import urljoin") == 2
    assert "uv pip download" not in promotion
    assert "uv publish" not in promotion

    runtime_candidate = (root / ".github/workflows/manual-runtime-image-candidate.yml").read_text(encoding="utf-8")
    assert "CANDIDATE_SIMPLE_URL: https://pypi.lan/carbonteq/dev/+simple/" in runtime_candidate
    assert "dependency_channel:" in runtime_candidate
    assert "DEPENDENCY_CHANNEL: ${{ inputs.dependency_channel }}" in runtime_candidate
    assert "- dev" in runtime_candidate
    assert "- stable" in runtime_candidate
    assert "- committed" in runtime_candidate
    assert "git diff --exit-code" in runtime_candidate
    assert "candidate index source must be unambiguous" in runtime_candidate
    assert "uv lock --upgrade-package" not in runtime_candidate
    assert "The pushed branch's uv.lock is the candidate authority" in runtime_candidate
    assert "uv sync --package posttrain-release --frozen --python 3.13" in runtime_candidate
    assert "uv sync --all-packages" not in runtime_candidate
    assert "posttrain-release sync-runtime-profile-pins" in runtime_candidate
    assert "posttrain-release lock-dependencies" in runtime_candidate
    assert "--project tools/quantization" in runtime_candidate
    assert (
        "--output-file packages/runtime-images/src/posttrain/runtime_images/containers/posttrain-job-kinds/locks/transform.lock.txt"
        in runtime_candidate
    )
    assert "runtime lock resolved an internal package outside" in runtime_candidate
    assert "posttrain-release images plan" in runtime_candidate
    assert ".release/runtime-image-plan.json" in runtime_candidate
    assert "/usr/local/share/ca-certificates/carbonteq-local-ai-caddy.crt" in runtime_candidate
    assert "--trust-bundle /etc/ssl/certs/ca-certificates.crt" not in runtime_candidate
    assert "            uv.lock" in runtime_candidate


def test_required_fork_index_check_uses_every_python_fork_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    import posttrain_release.fork_ledger as fork_ledger

    captured: dict[str, object] = {}

    def verify(packages: object, artifacts: object, simple_base_url: str) -> None:
        captured.update(packages=packages, artifacts=artifacts, simple_base_url=simple_base_url)

    monkeypatch.setattr(fork_ledger, "verify_index_artifacts", verify)
    root = Path(__file__).resolve().parents[_REPOSITORY_ROOT_DEPTH]

    assert verify_required_fork_index(root, "https://stable.example/+simple/") == (
        "carbonteq-trackio",
        "trl",
        "carbonteq-renderers",
        "causal-conv1d",
        "verl",
    )
    assert captured["packages"] == ["carbonteq-trackio", "trl", "carbonteq-renderers", "causal-conv1d", "verl"]
    assert captured["simple_base_url"] == "https://stable.example/+simple/"
    artifacts = captured["artifacts"]
    assert isinstance(artifacts, list)
    assert {item["filename"] for item in artifacts} == {
        "carbonteq_trackio-0.31.5.post14.dev36-py3-none-any.whl",
        "carbonteq_trackio-0.31.5.post14.dev36.tar.gz",
        "trl-1.20.0.dev4-py3-none-any.whl",
        "trl-1.20.0.dev4.tar.gz",
        "carbonteq_renderers-0.1.12.post1.dev4-py3-none-any.whl",
        "carbonteq_renderers-0.1.12.post1.dev4.tar.gz",
        # Wheel-only fork release: the retained platform wheel, no sdist.
        "causal_conv1d-1.7.0+cu130torch2.14-cp313-cp313-linux_x86_64.whl",
        "verl-0.10.0.post1-py3-none-any.whl",
        "verl-0.10.0.post1.tar.gz",
    }


@pytest.mark.skipif(which("uv") is None, reason="requires uv to validate the staged workspace lock")
def test_staged_workspace_syncs_with_the_projected_lock(tmp_path: Path) -> None:
    """Staging must not require a second dependency resolution to be installable."""

    source = tmp_path / "source"
    destination = tmp_path / "staged"
    (source / "release").mkdir(parents=True)
    (source / "release" / "manifest.toml").write_text('schema_version = 1\nversion = "0.3.0"\n', encoding="utf-8")
    (source / "pyproject.toml").write_text(
        """[dependency-groups]
dev = []

[tool.uv.workspace]
members = ["packages/*"]

[tool.uv]
package = false
""",
        encoding="utf-8",
    )
    package = source / "packages" / "widget"
    package.mkdir(parents=True)
    (package / "pyproject.toml").write_text(
        """[project]
name = "posttrain-widget"
version = "0.0.0"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/posttrain_widget"]
""",
        encoding="utf-8",
    )
    source_package = package / "src" / "posttrain_widget"
    source_package.mkdir(parents=True)
    (source_package / "__init__.py").write_text("", encoding="utf-8")

    subprocess.run(["uv", "lock", "--offline"], cwd=source, check=True, capture_output=True, text=True)
    source_lock = (source / "uv.lock").read_bytes()

    stage_release(source, destination)

    subprocess.run(
        ["uv", "sync", "--locked", "--offline", "--no-install-project"],
        cwd=destination,
        check=True,
        capture_output=True,
        text=True,
    )
    assert (source / "uv.lock").read_bytes() == source_lock
    assert 'name = "posttrain-widget"\nversion = "0.3.0"' in (destination / "uv.lock").read_text(encoding="utf-8")


def test_dependency_lock_generation_has_one_record(tmp_path: Path) -> None:
    _version_repository(tmp_path)
    (tmp_path / "uv.lock").write_text("updated lock\n", encoding="utf-8")
    quantization_lock = tmp_path / "tools/quantization/uv.lock"
    quantization_lock.parent.mkdir(parents=True)
    quantization_lock.write_text("quantization lock\n", encoding="utf-8")
    quantization_catalog = tmp_path / "packages/catalog/src/posttrain/catalog/base/quantization.yaml"
    quantization_catalog.write_text(
        "quantization:\n  example:\n    dependency_lock_digest: " + "a" * 64 + "\n",
        encoding="utf-8",
    )

    digest = lock_dependencies(tmp_path)

    document = tomllib.loads(
        (tmp_path / "packages/catalog/src/posttrain/catalog/base/locks.toml").read_text(encoding="utf-8")
    )
    assert set(document["locks"]) == {"trl-fork@current"}
    assert document["locks"]["trl-fork@current"]["dependency_lock_sha256"] == digest
    quantization_digest = hashlib.sha256(quantization_lock.read_bytes()).hexdigest()
    assert f"dependency_lock_digest: {quantization_digest}" in quantization_catalog.read_text(encoding="utf-8")


def test_rendered_lock_digests_come_from_the_shipped_locks() -> None:
    """The manifest can only ever claim what the shipped locks actually hash to."""
    document = tomllib.loads(_render_all())
    for variant in RUNTIME_VARIANTS:
        assert document["kinds"][variant]["lock_digest"] == lock_digest(constraint_lock(variant))


def test_transform_keeps_its_own_constraint_lock() -> None:
    document = tomllib.loads(_render_all())
    assert document["kinds"]["transform"]["constraint_lock"].endswith("transform.lock.txt")
    assert document["kinds"]["supervised"]["constraint_lock"].endswith("supervised.lock.txt")
    assert document["kinds"]["transform"]["lock_digest"] != document["kinds"]["supervised"]["lock_digest"]


def test_provided_packages_survive_rendering() -> None:
    lock = constraint_lock("eval")
    rendered = render_manifest(
        framework_version="1.0.0",
        default_prefix="registry.lan/carbonteq",
        base=PublishedImage(
            name="base",
            repository="posttrain-base",
            digest="sha256:" + "a" * 64,
            lock_digest=lock_digest(BASE_LOCK),
            constraint_lock=BASE_LOCK,
        ),
        kinds={
            "eval": PublishedImage(
                name="kinds.eval",
                repository="posttrain-kind-eval",
                digest="sha256:" + "b" * 64,
                lock_digest=lock_digest(lock),
                constraint_lock=lock,
                provided_packages=("verifiers",),
            )
        },
    )
    document = tomllib.loads(rendered)
    assert document["kinds"]["eval"]["provided_packages"] == ["verifiers"]


def test_backend_constraints_survive_rendering() -> None:
    image = _image("kinds.online-rl-verl-py313", "online-rl-verl-py313", "b")
    rendered = render_manifest(
        framework_version="1.0.0",
        default_prefix="registry.lan/carbonteq",
        base=PublishedImage(
            name="base",
            repository="posttrain-base",
            digest="sha256:" + "a" * 64,
            lock_digest=lock_digest(BASE_LOCK),
            constraint_lock=BASE_LOCK,
        ),
        kinds={
            "online-rl-verl-py313": PublishedImage(
                name=image.name,
                repository=image.repository,
                digest=image.digest,
                lock_digest=image.lock_digest,
                constraint_lock=image.constraint_lock,
                backend_constraint_lock=VERL_BACKEND_LOCK,
                backend_lock_digest=lock_digest(VERL_BACKEND_LOCK),
                backend_provided_packages=("verl",),
                backend_runtime_identity=backend_runtime_identity("online-rl-verl-py313"),
            )
        },
    )
    document = tomllib.loads(rendered)
    published = document["kinds"]["online-rl-verl-py313"]
    assert published["backend_constraint_lock"] == VERL_BACKEND_LOCK.as_posix()
    assert published["backend_lock_digest"] == lock_digest(VERL_BACKEND_LOCK)
    assert published["backend_provided_packages"] == ["verl"]
    identity = backend_runtime_identity("online-rl-verl-py313")
    assert identity is not None
    assert published["backend_source_revision"] == identity.source_revision


def test_an_empty_release_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one job-kind image"):
        render_manifest(
            framework_version="1.0.0",
            default_prefix="registry.lan/carbonteq",
            base=PublishedImage(
                name="base",
                repository="posttrain-base",
                digest="sha256:" + "a" * 64,
                lock_digest=lock_digest(BASE_LOCK),
                constraint_lock=BASE_LOCK,
            ),
            kinds={},
        )


def test_the_shipped_manifest_matches_what_the_renderer_would_produce() -> None:
    """The committed manifest must be generated output, not hand-edited.

    Digests differ because the shipped manifest records a real publication, so
    only the generated structure is compared.
    """
    # Candidate source may already contain regenerated locks while preserving
    # the last published manifest until the image build reads back new digests.
    # This test checks renderer structure, not whether that older publication
    # can still be selected by a consumer (the strict manifest tests cover
    # that release invariant).
    shipped = load_manifest(verify_locks=False, verify_variants=False)
    rendered = tomllib.loads(_render_all())
    assert set(rendered["kinds"]) == set(shipped.kinds)
    strict_manifest: object | None
    try:
        strict_manifest = load_manifest()
    except ManifestError:
        strict_manifest = None
    for variant, image in shipped.kinds.items():
        assert rendered["kinds"][variant]["repository"] == image.repository
        if strict_manifest is not None:
            assert rendered["kinds"][variant]["constraint_lock"] == image.constraint_lock.as_posix()
            assert rendered["kinds"][variant]["lock_digest"] == image.lock_digest
            assert rendered["kinds"][variant].get("backend_constraint_lock") == (
                image.backend_constraint_lock.as_posix() if image.backend_constraint_lock else None
            )
            assert rendered["kinds"][variant].get("backend_lock_digest") == image.backend_lock_digest
            assert rendered["kinds"][variant].get("backend_source_revision") == (
                image.backend_runtime_identity.source_revision if image.backend_runtime_identity else None
            )


def test_unknown_variant_is_rejected() -> None:
    from posttrain_release.publish import _normalize_variants

    with pytest.raises(ValueError, match="unknown runtime variant"):
        _normalize_variants(["nope"])


def test_variant_subset_preserves_canonical_order() -> None:
    from posttrain_release.publish import _normalize_variants

    assert _normalize_variants(["transform", "eval"]) == ("eval", "transform")


def test_verl_build_variables_come_from_the_current_runtime_profile() -> None:
    from posttrain_release.publish import _bake_variables

    identity = backend_runtime_identity("online-rl-verl-py313")
    assert identity is not None

    variables = _bake_variables(
        created="2026-08-13T00:00:00Z",
        revision="a" * 40,
        version="0.3.16rc5",
        base_image="registry.lan/carbonteq/posttrain-base@sha256:" + "b" * 64,
        variant="online-rl-verl-py313",
    )

    assert variables["DEPENDENCY_LOCK_SHA256"] == identity.dependency_lock_digest
    assert variables["FORK_REVISION"] == identity.source_revision
    assert variables["SOURCE_REPOSITORY"] == identity.source_repository
    assert variables["SOURCE_REVISION"] == "841e78aba299972da109b40d1c740404cc4dc42a"
    assert variables["CREATED"] == "2026-08-23T18:31:48+05:00"
    assert variables["VERSION"] == "0.3.21"
    assert variables["RELEASE_CREATED"] == "2026-08-13T00:00:00Z"
    assert variables["RELEASE_SOURCE_REVISION"] == "a" * 40
    assert variables["RELEASE_VERSION"] == "0.3.16rc5"


def test_verl_reproducibility_epoch_is_runtime_lineage_owned() -> None:
    from posttrain.runtime_images import runtime_cache_lineage, runtime_reproducibility_epoch

    assert runtime_reproducibility_epoch("online-rl-verl-py313") == 1_787_491_908
    assert runtime_reproducibility_epoch("serve") is None
    assert runtime_cache_lineage("online-rl-verl-py313") is not None


def test_unchanged_runtime_images_are_reused_across_framework_versions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A patch release must not rebuild runtime layers just to relabel them."""
    import posttrain_release.publish as publish

    root = publish.cached_definition_root()
    trust = tmp_path / "internal-ca.pem"
    trust.write_text("test internal authority\n", encoding="utf-8")
    trust_digest = publish._trust_bundle_digest(trust)
    base_digest = "sha256:" + "a" * 64
    base = PublishedImage(
        name="base",
        repository="posttrain-base",
        digest=base_digest,
        lock_digest=lock_digest(BASE_LOCK),
        constraint_lock=BASE_LOCK,
        runtime_source_digest=publish._base_source_digest(root),
        trust_bundle_digest=trust_digest,
    )
    kinds = {
        variant: PublishedImage(
            name=f"kinds.{variant}",
            repository=f"posttrain-kind-{variant}",
            digest="sha256:" + f"{index:x}" * 64,
            lock_digest=lock_digest(constraint_lock(variant)),
            constraint_lock=constraint_lock(variant),
            runtime_source_digest=publish._kind_source_digest(root, variant),
            base_digest=base_digest,
            backend_constraint_lock=(VERL_BACKEND_LOCK if variant == "online-rl-verl-py313" else None),
            backend_lock_digest=(lock_digest(VERL_BACKEND_LOCK) if variant == "online-rl-verl-py313" else None),
            backend_runtime_identity=backend_runtime_identity(variant),
        )
        for index, variant in enumerate(RUNTIME_VARIANTS)
    }
    prior = PublishedManifest(
        schema_version=1,
        framework_version="0.3.7",
        default_prefix="registry.lan/carbonteq",
        base=base,
        kinds=kinds,
    )
    monkeypatch.setattr(publish, "load_manifest", lambda **_: prior)

    class Builder:
        def __init__(self) -> None:
            self.builds = 0
            self.verified: list[str] = []

        def build(self, request: object) -> object:
            self.builds += 1
            raise AssertionError(f"unexpected runtime build: {request}")

        def has_receipt(self, request: object) -> bool:
            return False

        def verify_remote(self, image: object) -> None:
            self.verified.append(str(image))

    builder = Builder()
    rendered = publish.publish_release(
        prefix="registry.lan/carbonteq",
        framework_version="0.3.8",
        created="2026-08-12T00:00:00Z",
        revision="a" * 40,
        builder=builder,  # type: ignore[arg-type]
        trust_bundle=trust,
        parallel=False,
    )

    document = tomllib.loads(rendered)
    assert builder.builds == 0
    assert len(builder.verified) == len(RUNTIME_VARIANTS) + 1
    assert document["framework_version"] == "0.3.8"
    assert document["base"]["trust_bundle_digest"] == trust_digest
    assert document["kinds"]["eval"]["base_digest"] == base_digest


def test_kind_source_selection_is_variant_local() -> None:
    import posttrain_release.publish as publish

    supervised = set(publish._kind_source_paths("supervised"))
    serve = set(publish._kind_source_paths("serve"))
    verl = set(publish._kind_source_paths("online-rl-verl-py313"))

    assert Path("containers/posttrain-job-kinds/profiles/supervised.txt") in supervised
    assert Path("containers/posttrain-job-kinds/profiles/serve.txt") not in supervised
    assert Path("containers/posttrain-job-kinds/profiles/serve.txt") in serve
    assert Path("containers/posttrain-job-kinds/Dockerfile.vllm") in serve
    assert Path("containers/posttrain-job-kinds/Dockerfile.vllm") not in supervised
    assert Path("containers/posttrain-job-kinds/locks/vllm-common.lock.txt") in serve
    assert Path("containers/posttrain-job-kinds/profiles/vllm-common.txt") in serve
    assert Path("containers/posttrain-job-kinds/profiles/supervised.txt") in set(
        publish._kind_source_paths("online-rl-trl-py312")
    )
    assert Path("containers/posttrain-job-kinds/profiles/serve.txt") in set(publish._kind_source_paths("eval"))
    assert Path("containers/posttrain-job-kinds/verl-py313") in verl
    assert Path("containers/posttrain-job-kinds/Dockerfile") not in verl
    assert Path("containers/posttrain-job-kinds/docker-bake.hcl") not in verl
    assert publish._kind_bake_file("online-rl-verl-py313") == Path(
        "containers/posttrain-job-kinds/verl-py313/docker-bake.hcl"
    )
    assert publish._kind_bake_file("serve") == Path("containers/posttrain-job-kinds/docker-bake.hcl")


def test_public_ci_trackio_mirror_matches_locked_distribution() -> None:
    root = Path(__file__).resolve().parents[_REPOSITORY_ROOT_DEPTH]
    lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    trackio = next(package for package in lock["package"] if package["name"] == "carbonteq-trackio")
    wheel = next(item for item in trackio["wheels"] if item["url"].endswith(".whl"))
    wheel_sha256 = wheel["hash"].removeprefix("sha256:")
    version = trackio["version"]
    filename = f"carbonteq_trackio-{version}-py3-none-any.whl"
    workflow = (root / ".github/workflows/quality.yml").read_text(encoding="utf-8")

    assert (
        "CARBONTEQ_TRACKIO_WHEEL_URL: "
        f"https://github.com/carbonteq-ai/trackio/releases/download/carbonteq-v{version}/{filename}"
    ) in workflow
    assert f"CARBONTEQ_TRACKIO_WHEEL_SHA256: {wheel_sha256}" in workflow
    assert f"POSTTRAIN_CONSUMER_EXTRA_WHEELS: /tmp/{filename}" in workflow
    assert "uv lock --check" not in workflow
    assert workflow.count("uv sync --frozen") == 4
    assert workflow.count("--no-install-package carbonteq-trackio") == 4


def test_public_ci_trl_mirror_matches_selected_distribution() -> None:
    root = Path(__file__).resolve().parents[_REPOSITORY_ROOT_DEPTH]
    lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    trackio = next(package for package in lock["package"] if package["name"] == "carbonteq-trackio")
    train = tomllib.loads((root / "packages/train/pyproject.toml").read_text(encoding="utf-8"))
    selection = train["tool"]["posttrain"]["trl"]
    version = selection["version"]
    release_tag = selection["release-tag"]
    wheel_sha256 = selection["wheel-sha256"]
    filename = f"trl-{version}-py3-none-any.whl"
    workflow = (root / ".github/workflows/quality.yml").read_text(encoding="utf-8")

    assert (
        f"CARBONTEQ_TRL_WHEEL_URL: https://github.com/carbonteq-ai/trl/releases/download/{release_tag}/{filename}"
    ) in workflow
    assert f"CARBONTEQ_TRL_WHEEL_SHA256: {wheel_sha256}" in workflow
    assert f"CARBONTEQ_TRL_WHEEL_PATH: /tmp/{filename}" in workflow
    assert (
        f"POSTTRAIN_CONSUMER_EXTRA_WHEELS: /tmp/carbonteq_trackio-{trackio['version']}-py3-none-any.whl:/tmp/{filename}"
    ) in workflow
    assert "--extra trl" in workflow
    assert "--no-install-package carbonteq-trackio --no-install-package trl" in workflow
    assert 'uv pip install --python .venv/bin/python --no-deps "${CARBONTEQ_TRL_WHEEL_PATH}"' in workflow


def test_public_ci_causal_conv1d_mirror_matches_selected_wheel() -> None:
    root = Path(__file__).resolve().parents[_REPOSITORY_ROOT_DEPTH]
    train = tomllib.loads((root / "packages/train/pyproject.toml").read_text(encoding="utf-8"))
    selection = train["tool"]["posttrain"]["causal-conv1d"]
    filename = selection["wheel-filename"]
    workflow = (root / ".github/workflows/quality.yml").read_text(encoding="utf-8")

    url_tag = selection["release-tag"].replace("+", "%2B")
    url_file = filename.replace("+", "%2B")
    assert (
        "CARBONTEQ_CAUSAL_CONV1D_WHEEL_URL: "
        f"https://github.com/carbonteq-ai/causal-conv1d/releases/download/{url_tag}/{url_file}"
    ) in workflow
    assert f"CARBONTEQ_CAUSAL_CONV1D_WHEEL_SHA256: {selection['wheel-sha256']}" in workflow
    assert f"CARBONTEQ_CAUSAL_CONV1D_WHEEL_PATH: /tmp/{filename}" in workflow
    assert f":/tmp/{filename}\n" in workflow
    assert "--no-install-package causal-conv1d" in workflow


def test_final_release_verifies_and_stages_one_candidate_materialization() -> None:
    root = Path(__file__).resolve().parents[_REPOSITORY_ROOT_DEPTH]
    workflow = (root / ".github/workflows/release.yml").read_text(encoding="utf-8")

    assert 'candidate_materialization_receipt="$(find .release/candidate' in workflow
    assert "posttrain-release materialization-check" in workflow
    assert '--source-sha "${candidate_sha}"' in workflow
    assert '--source-tree "${candidate_tree}"' in workflow
    assert '--readiness-receipt "${candidate_readiness}"' in workflow
    assert 'cp -a "${candidate_materialization}" .release/materialization' in workflow
    assert "committed runtime image manifest differs from the accepted candidate" not in workflow
    assert "candidate_manifest" not in workflow
    assert "candidate_runtime_locks" not in workflow


def test_release_can_read_prior_manifest_while_adding_a_variant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import posttrain.runtime_images.manifest as manifest_module

    original_variants = manifest_module.RUNTIME_VARIANTS
    monkeypatch.setattr(
        manifest_module,
        "RUNTIME_VARIANTS",
        (*original_variants, "new-runtime"),
    )
    manifest_module.load_manifest.cache_clear()
    try:
        with pytest.raises(ManifestError, match="new-runtime"):
            manifest_module.load_manifest(verify_locks=False)

        prior = manifest_module.load_manifest(
            verify_locks=False,
            verify_variants=False,
        )
        assert prior.kinds
        assert "new-runtime" not in prior.kinds
    finally:
        manifest_module.load_manifest.cache_clear()

    """Publishing must be unreachable from a consumer environment.

    `posttrain` is what a project developer installs. If it depended on this
    package, release authority would land in every consumer's environment.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parents[_REPOSITORY_ROOT_DEPTH]
    consumer = tomllib.loads((root / "apps/cli/pyproject.toml").read_text(encoding="utf-8"))
    declared = consumer["project"]["dependencies"]
    optional = [
        dependency for extra in consumer["project"].get("optional-dependencies", {}).values() for dependency in extra
    ]
    assert not any("posttrain-release" in item for item in [*declared, *optional])


def test_kinds_that_provide_verifiers_also_provide_its_locked_renderers_fork() -> None:
    """A provided package's maintained dependency must not reach the portable environment lock.

    The kind lock pins carbonteq-renderers as an internal-index URL; emitting it
    made every Verifiers environment compile fail with a non-portable source.
    """
    from posttrain_release.publish import _provided_packages

    root = (
        Path(__file__).resolve().parents[_REPOSITORY_ROOT_DEPTH]
        / "packages/runtime-images/src/posttrain/runtime_images"
    )
    assert _provided_packages("online-rl-trl-py312", root) == ("verifiers", "carbonteq-renderers")
    assert _provided_packages("eval", root) == ("verifiers", "carbonteq-renderers")
    assert _provided_packages("serve", root) == ()
    manifest = (root / "published.toml").read_text(encoding="utf-8")
    assert 'provided_packages = ["verifiers"]\n' not in manifest


def test_verl_declares_verifiers_provided_in_both_environments() -> None:
    """Environment wheels compile against both veRL roles.

    With no provided packages the backend compile emitted Verifiers as an
    unhashed Git URL and every veRL environment pack failed.
    """
    from posttrain_release.publish import _backend_provided_packages, _provided_packages

    root = (
        Path(__file__).resolve().parents[_REPOSITORY_ROOT_DEPTH]
        / "packages/runtime-images/src/posttrain/runtime_images"
    )
    assert _provided_packages("online-rl-verl-py313", root) == ("verifiers", "carbonteq-renderers")
    assert _backend_provided_packages("online-rl-verl-py313", root) == ("verifiers", "carbonteq-renderers")
    assert _backend_provided_packages("online-rl-trl-py312", root) == ()


def _locked_verifiers_script() -> Any:
    import importlib.util

    root = Path(__file__).resolve().parents[_REPOSITORY_ROOT_DEPTH]
    spec = importlib.util.spec_from_file_location("locked_verifiers", root / "scripts/ci/locked_verifiers.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ci_installs_environments_against_and_requires_the_locked_verifiers(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[_REPOSITORY_ROOT_DEPTH]
    script = _locked_verifiers_script()
    version, repository, commit = script.locked_verifiers()
    assert repository == "https://github.com/carbonteq-ai/verifiers.git" and len(commit) == 40
    assert script.constraint() == f"verifiers @ git+{repository}@{commit}"

    workflow = (root / ".github/workflows/quality.yml").read_text(encoding="utf-8")
    assert ".venv/bin/python scripts/ci/locked_verifiers.py constraint > /tmp/locked-verifiers.txt" in workflow
    assert "--constraint /tmp/locked-verifiers.txt" in workflow
    assert ".venv/bin/python scripts/ci/locked_verifiers.py check" in workflow
    # Every environment package CI installs pins the framework's Verifiers.
    assert "verifiers-environments.git@494b91221820627742dbc5d5afef757b1529dd86" in workflow
    assert "d994073b9632e73c96a57865683133d7a6ebc4bf" not in workflow

    try:
        from importlib.metadata import distribution

        distribution("verifiers")
    except Exception:
        pytest.skip("the verifiers extra is not installed")
    assert script.check() == f"verifiers {version} {repository}@{commit}"
    other = tmp_path / "uv.lock"
    other.write_text((root / "uv.lock").read_text(encoding="utf-8").replace(commit, "0" * 40), encoding="utf-8")
    with pytest.raises(SystemExit, match="installed verifiers is not the locked build"):
        script.check(other)
