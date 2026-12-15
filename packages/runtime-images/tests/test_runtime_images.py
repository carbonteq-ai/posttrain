from __future__ import annotations

import hashlib
import re
from pathlib import PurePosixPath

import pytest
from posttrain.runtime_images import (
    BASE_BAKE_FILE,
    BASE_LOCK,
    JOB_BAKE_FILE,
    KIND_BAKE_FILE,
    RUNTIME_VARIANTS,
    TRANSFORM_LOCK,
    VERL_BACKEND_LOCK,
    backend_constraint_lock,
    constraint_lock,
    definition_root,
    lock_digest,
    read_lock,
)

_WORKSPACE_LOCK = PurePosixPath("containers/posttrain-job-kinds/locks/workspace.lock.txt")


def test_definition_root_exposes_all_three_image_levels() -> None:
    with definition_root() as root:
        for bake in (BASE_BAKE_FILE, KIND_BAKE_FILE, JOB_BAKE_FILE):
            assert (root / bake).is_file(), f"missing shipped bake file: {bake}"


def test_shipped_dockerfile_input_paths_resolve_against_the_definition_root() -> None:
    """Every `COPY containers/...` in a shipped Dockerfile must resolve.

    This is the property that lets the build context point at the definition
    root without editing any shipped Dockerfile or bake file.
    """
    copied = re.compile(r"^COPY\s+(containers/\S+)", re.MULTILINE)
    with definition_root() as root:
        dockerfiles = (
            root / "containers/posttrain-base/Dockerfile",
            root / "containers/posttrain-job-kinds/Dockerfile",
            root / "containers/posttrain-job-kinds/Dockerfile.vllm",
        )
        for dockerfile in dockerfiles:
            referenced = copied.findall(dockerfile.read_text())
            assert referenced, f"expected context inputs in {dockerfile}"
            for path in referenced:
                assert (root / path).exists(), f"{dockerfile} copies missing {path}"


def test_actual_job_from_arguments_are_declared_in_global_scope() -> None:
    """Every variable expanded by FROM must precede the first build stage."""

    with definition_root() as root:
        dockerfile = (root / "containers/posttrain-job/Dockerfile").read_text()

    global_scope = dockerfile.split("\nFROM ", 1)[0]
    assert "ARG JOB_CONTEXT_REF" in global_scope
    assert "ARG POSTTRAIN_KIND_IMAGE" in global_scope


def test_actual_job_verifies_source_before_package_build_backends_run() -> None:
    """Build metadata created by uv must not invalidate sealed source inputs."""

    with definition_root() as root:
        dockerfile = (root / "containers/posttrain-job/Dockerfile").read_text()

    copied = dockerfile.index("COPY --from=packaged-context /sources/ sources/")
    verified = dockerfile.index("# Verify immutable source inputs")
    installed = dockerfile.index("--requirement locks/code.requirements.txt")
    assert copied < verified < installed


def test_actual_job_copies_activation_resources_before_offline_qualification() -> None:
    with definition_root() as root:
        dockerfile = (root / "containers/posttrain-job/Dockerfile").read_text()
    copied = dockerfile.index("COPY --from=packaged-context /environment-resources/ environment-resources/")
    qualified = dockerfile.index("posttrain-runtime qualify")
    assert copied < qualified


def test_actual_job_can_apply_only_a_digest_bound_backend_development_source() -> None:
    with definition_root() as root:
        dockerfile = (root / "containers/posttrain-job/Dockerfile").read_text()

    assert "ARG BACKEND_SOURCE_DIGEST" in dockerfile
    assert "staged backend source differs from its package digest" in dockerfile
    assert "online-rl-trl-py312" in dockerfile
    assert "online-rl-verl-py313" in dockerfile
    with definition_root() as root:
        bake = (root / "containers/posttrain-job/docker-bake.hcl").read_text()
    assert 'variable "BACKEND_SOURCE_DIGEST"' in bake
    assert "BACKEND_SOURCE_DIGEST = BACKEND_SOURCE_DIGEST" in bake


def test_eval_kind_installs_one_locked_runtime_and_marks_it_preinstalled() -> None:
    with definition_root() as root:
        dockerfile = (root / "containers/posttrain-job-kinds/Dockerfile.vllm").read_text()
    assert "null_harness_warmup.py" not in dockerfile
    assert "uv sync --script" not in dockerfile
    assert "--constraint /opt/posttrain/locks/eval.lock.txt" in dockerfile
    assert 'POSTTRAIN_VERIFIERS_PREINSTALLED="1"' in dockerfile


def test_compatible_vllm_kinds_share_one_locked_parent_layer() -> None:
    with definition_root() as root:
        dockerfile = (root / "containers/posttrain-job-kinds/Dockerfile.vllm").read_text()
        vllm_lock = root / "containers/posttrain-job-kinds/locks/vllm-common.lock.txt"
        vllm_profile = root / "containers/posttrain-job-kinds/profiles/vllm-common.txt"

    shared_start = dockerfile.index("FROM kind-common AS vllm-kind-common")
    first_variant = dockerfile.index("FROM vllm-kind-common AS online-rl-trl-py312-dependencies", shared_start)
    shared_stage = dockerfile[shared_start:first_variant]
    assert "vllm-common.lock.txt" in shared_stage
    assert "profiles/vllm-common.txt" in shared_stage
    assert "--requirement /opt/posttrain/profiles/vllm-common.txt" in shared_stage
    assert "VLLM_USE_PRECOMPILED=1" in shared_stage
    assert 'VLLM_PRECOMPILED_WHEEL_LOCATION="${wheel}"' in shared_stage
    assert 'VLLM_BINARY_WHEEL_SHA256="c1d27131' in dockerfile[:shared_start]
    assert 'VLLM_USE_FLASHINFER_SAMPLER="0"' not in shared_stage
    assert dockerfile.count('ENV VLLM_USE_FLASHINFER_SAMPLER="0"') == 3
    assert vllm_lock.is_file()
    assert "vllm==0.35.0.post1+precompiled" in vllm_profile.read_text(encoding="utf-8")
    for stage in ("online-rl-trl-py312-dependencies", "eval-dependencies", "serve-dependencies"):
        assert f"FROM vllm-kind-common AS {stage}" in dockerfile
        variant = dockerfile[dockerfile.index(f"AS {stage}") :]
        variant = variant[: variant.index("\nFROM ")]
        # Resolving the locked Git vLLM must take the precompiled path, never nvcc.
        assert "sh /opt/posttrain/vllm-precompiled.sh uv pip install" in variant
        assert "id=posttrain-vllm-wheels" in variant


def test_base_accepts_a_build_secret_ca_bundle_without_disabling_tls() -> None:
    with definition_root() as root:
        dockerfile = (root / "containers/posttrain-base/Dockerfile").read_text()

    assert "--mount=type=secret,id=posttrain_ca_bundle,required=false" in dockerfile
    assert 'ARG POSTTRAIN_TRUST_BUNDLE_SHA256="absent"' in dockerfile
    assert 'test -n "${POSTTRAIN_TRUST_BUNDLE_SHA256}"' in dockerfile
    assert "cat /run/secrets/posttrain_ca_bundle >>" in dockerfile
    assert "/etc/ssl/certs/ca-certificates.crt" in dockerfile
    assert "install -m 0644 /run/secrets/posttrain_ca_bundle" not in dockerfile
    assert "trusted-host" not in dockerfile
    assert "allow-insecure" not in dockerfile


def test_base_package_cache_is_scoped_to_the_immutable_lock() -> None:
    with definition_root() as root:
        dockerfile = (root / "containers/posttrain-base/Dockerfile").read_text()

    assert "ARG LOCK_DIGEST" in dockerfile
    assert "id=posttrain-base-uv-${LOCK_DIGEST}" in dockerfile


def test_base_preinstalls_sshd_for_offline_worker_bootstrap() -> None:
    with definition_root() as root:
        dockerfile = (root / "containers/posttrain-base/Dockerfile").read_text()

    assert "openssh-server" in dockerfile
    assert "command -v sshd" in dockerfile


def test_runtime_variants_match_the_published_bake_targets() -> None:
    published = re.compile(r'^target "posttrain-kind-([a-z0-9-]+)" \{', re.MULTILINE)
    with definition_root() as root:
        targets = published.findall((root / KIND_BAKE_FILE).read_text())
    assert set(RUNTIME_VARIANTS) == {t for t in targets if not t.endswith("-smoke")}


@pytest.mark.parametrize("variant", RUNTIME_VARIANTS)
def test_every_variant_names_a_shipped_constraint_lock(variant: str) -> None:
    lock = constraint_lock(variant)
    assert read_lock(lock), f"{variant} constraint lock is empty"


def test_every_kind_has_its_own_runtime_closure() -> None:
    locks = {variant: constraint_lock(variant) for variant in RUNTIME_VARIANTS}
    assert len(set(locks.values())) == len(RUNTIME_VARIANTS)
    assert locks["supervised"].name == "supervised.lock.txt"
    assert locks["online-rl-trl-py312"].name == "online-rl-trl-py312.lock.txt"
    assert locks["online-rl-verl-py313"].name == "online-rl-verl-py313.lock.txt"
    assert locks["eval"].name == "eval.lock.txt"
    assert locks["serve"].name == "serve.lock.txt"
    assert constraint_lock("transform") == TRANSFORM_LOCK


def test_verl_is_the_only_variant_with_separate_backend_constraints() -> None:
    selected = {variant: backend_constraint_lock(variant) for variant in RUNTIME_VARIANTS}
    assert selected == {
        "supervised": None,
        "online-rl-trl-py312": None,
        "online-rl-verl-py313": VERL_BACKEND_LOCK,
        "eval": None,
        "serve": None,
        "transform": None,
    }
    assert read_lock(VERL_BACKEND_LOCK)


def test_constraint_lock_rejects_unknown_variants() -> None:
    with pytest.raises(ValueError, match="unknown runtime variant"):
        constraint_lock("unknown-runtime")


def test_lock_digest_is_computed_from_the_shipped_bytes() -> None:
    assert lock_digest() == hashlib.sha256(read_lock(BASE_LOCK)).hexdigest()
    assert lock_digest() == lock_digest(BASE_LOCK)
    assert lock_digest(TRANSFORM_LOCK) != lock_digest(BASE_LOCK)


def test_every_shipped_lock_has_a_distinct_stable_digest() -> None:
    """Identity comes from the bytes, never from a value restated in a test.

    An earlier version of this test asserted one hardcoded digest. That is the
    same hand transcription this package exists to remove: it has to be edited
    by a human every time a lock legitimately changes, and a wrong edit makes
    it agree with nothing. Whether a published image still matches its lock is
    checked against the manifest in test_manifest.py, from the shipped bytes.
    """
    locks = {BASE_LOCK, *(constraint_lock(variant) for variant in RUNTIME_VARIANTS)}
    digests = {lock_digest(lock) for lock in locks}
    assert len(digests) == len(locks)
    assert all(len(d) == 64 and d == d.lower() for d in digests)
    assert lock_digest(BASE_LOCK) == lock_digest(BASE_LOCK)


def _logical_requirements(lock: PurePosixPath) -> dict[str, str]:
    """Read pip-compile blocks without treating comments as requirements."""

    blocks = re.split(r"\n(?=[A-Za-z0-9_.-]+(?:\s+@|==))", read_lock(lock).decode("utf-8"))
    requirements: dict[str, str] = {}
    for block in blocks:
        first = block.lstrip().splitlines()[0] if block.strip() else ""
        match = re.match(r"(?P<name>[A-Za-z0-9_.-]+)(?:\s+@|==)", first)
        if match is not None:
            requirements[match.group("name").lower().replace("_", "-")] = block
    return requirements


def test_narrow_runtime_locks_pin_every_profile_root_and_artifact() -> None:
    """Each image closure is independently installable and immutable.

    Git requirements cannot participate in pip's hash mode, so their full
    commit is the immutable receipt. Every wheel/sdist requirement must carry
    a SHA-256 hash selected from the authoritative workspace resolution.
    """

    expected_roots = {
        BASE_LOCK: {"torch", "triton"},
        constraint_lock("supervised"): {"carbonteq-trackio", "pydantic", "pyyaml", "trl"},
        constraint_lock("online-rl-trl-py312"): {
            "carbonteq-trackio",
            "trl",
            "verifiers",
            "vllm",
            "vllm-spark2-5-plugin",
        },
        constraint_lock("online-rl-verl-py313"): {"carbonteq-trackio", "verifiers"},
        constraint_lock("eval"): {
            "carbonteq-trackio",
            "datasets",
            "verifiers",
            "vllm",
            "vllm-spark2-5-plugin",
        },
        constraint_lock("serve"): {
            "carbonteq-trackio",
            "torchaudio",
            "torchvision",
            "vllm",
            "vllm-spark2-5-plugin",
        },
        TRANSFORM_LOCK: {
            "carbonteq-trackio",
            "datasets",
            "llmcompressor",
            "pydantic",
            "pyyaml",
            "torch",
            "transformers",
        },
    }
    for lock, roots in expected_roots.items():
        requirements = _logical_requirements(lock)
        assert roots <= set(requirements), f"{lock} omits profile root(s) {sorted(roots - set(requirements))}"
        for name, requirement in requirements.items():
            if "git+https://" in requirement:
                assert re.search(r"git\+https://[^@\s]+@[0-9a-f]{40}(?:\s|$)", requirement), (lock, name)
            else:
                assert "--hash=sha256:" in requirement or "#sha256=" in requirement, (lock, name)


def test_every_kind_lock_agrees_with_the_shared_runtime_profile() -> None:
    """A shared profile pin must never contradict a selected kind closure.

    The transform closure is maintained by the isolated quantization lock,
    whereas the other kind closures are projected from the workspace lock.
    Both are installed alongside ``profiles/common.txt`` by the Dockerfile, so
    this catches a stale isolated closure before an OCI build reaches pip.
    """

    with definition_root() as root:
        profile = root / "containers/posttrain-job-kinds/profiles/common.txt"
        shared = {
            name.lower().replace("_", "-"): version
            for line in profile.read_text(encoding="utf-8").splitlines()
            if (match := re.fullmatch(r"([A-Za-z0-9_.-]+)==([^ ;]+)", line))
            for name, version in (match.groups(),)
        }
    assert shared
    for variant in RUNTIME_VARIANTS:
        requirements = _logical_requirements(constraint_lock(variant))
        for name, version in shared.items():
            first_line = requirements[name].lstrip().splitlines()[0]
            assert f"=={version}" in first_line or f"-{version}-" in first_line, (variant, name, first_line)


def test_base_runtime_lock_includes_cuda_dependencies_selected_by_torch_extras() -> None:
    """Torch's locked CUDA toolkit edge requests the cudart extra.

    The base lock is installed with ``--require-hashes`` and therefore cannot
    rely on the package installer to resolve an omitted optional dependency at
    image-build time.
    """

    requirements = _logical_requirements(BASE_LOCK)
    assert "cuda-toolkit" in requirements
    assert "nvidia-cuda-runtime" in requirements


def test_every_kind_installs_the_shared_framework_runtime() -> None:
    """Every actual job can start the framework and default Trackio adapter."""

    with definition_root() as root:
        dockerfile = (root / "containers/posttrain-job-kinds/Dockerfile").read_text()
        job_dockerfile = (root / "containers/posttrain-job/Dockerfile").read_text()

    transform = dockerfile.split("FROM kind-common AS transform-dependencies", 1)[1].split(
        "FROM supervised-dependencies AS supervised", 1
    )[0]
    assert "profiles/common.txt" in transform
    assert "--requirement /opt/posttrain/profiles/common.txt" in transform
    assert "trackio" in dockerfile.split("FROM transform AS transform-smoke", 1)[1]
    assert "posttrain_tracking_trackio.adapter, trackio" in job_dockerfile


def test_base_runtime_lock_retains_the_reviewed_mirrored_triton_artifact() -> None:
    requirements = _logical_requirements(BASE_LOCK)
    assert requirements["triton"].startswith(
        "triton @ https://files.pythonhosted.org/packages/b0/b6/3394d5548404c1cabd1dadadd28d0b3f9478db1dff8180da53bb3f0a1e19/"
    )
    assert "#sha256=1f0497218e26b7d79773ad9c2a3fa3b539ee69f587a13fac2e552b1d322a8015" in requirements["triton"]


def test_base_runtime_lock_retains_the_reviewed_torch_artifact() -> None:
    requirements = _logical_requirements(BASE_LOCK)
    assert requirements["torch"].startswith(
        "torch @ https://download-r2.pytorch.org/whl/cu130/torch-2.14.0%2Bcu130-cp313-cp313-manylinux_2_28_x86_64.whl"
    )
    assert "#sha256=745010695e0458d6f28accb697b5371b6fd245aa8696530165f972cd126bbd8d" in requirements["torch"]


def test_narrow_runtime_locks_only_select_artifacts_from_the_workspace_resolution() -> None:
    """Per-kind compilation cannot silently resolve a different dependency.

    The base and non-transform kind locks project the framework workspace
    resolution. Transform remains intentionally separate because its profile
    is governed by ``tools/quantization/uv.lock``. The selected requirement
    identity and every retained artifact hash must nevertheless be present in
    the workspace resolution that the release lock names as authoritative.
    """

    workspace = _logical_requirement_blocks(_WORKSPACE_LOCK)
    narrow_locks = (
        BASE_LOCK,
        *(constraint_lock(variant) for variant in RUNTIME_VARIANTS if variant != "transform"),
    )
    for lock in narrow_locks:
        for name, requirement in _logical_requirements(lock).items():
            candidates = workspace.get(name, ())
            assert candidates, f"{lock} resolves {name} outside the workspace lock"
            observed = _requirement_hashes(requirement)
            if " @ " in _requirement_identity(requirement):
                workspace_requirement = (
                    next((item for item in candidates if observed & _requirement_hashes(item)), None)
                    if observed
                    else next(
                        (
                            item
                            for item in candidates
                            if _requirement_identity(requirement) == _requirement_identity(item)
                        ),
                        None,
                    )
                )
            else:
                workspace_requirement = next(
                    (item for item in candidates if _requirement_identity(requirement) == _requirement_identity(item)),
                    None,
                )
            assert workspace_requirement is not None, (lock, name)
            assert _requirement_hashes(requirement) <= _requirement_hashes(workspace_requirement), (lock, name)


def _requirement_identity(requirement: str) -> str:
    """Return the version/direct-reference line without comments or hashes."""

    return requirement.lstrip().splitlines()[0].rstrip(" \\").split(" ;", 1)[0]


def _requirement_hashes(requirement: str) -> set[str]:
    return set(re.findall(r"--hash=sha256:([0-9a-f]{64})", requirement)) | set(
        re.findall(r"#sha256=([0-9a-f]{64})", requirement)
    )


def _logical_requirement_blocks(lock: PurePosixPath) -> dict[str, tuple[str, ...]]:
    """Return every marker-specific workspace block for each package name."""

    blocks = re.split(r"\n(?=[A-Za-z0-9_.-]+(?:\s+@|==))", read_lock(lock).decode("utf-8"))
    requirements: dict[str, list[str]] = {}
    for block in blocks:
        first = block.lstrip().splitlines()[0] if block.strip() else ""
        match = re.match(r"(?P<name>[A-Za-z0-9_.-]+)(?:\s+@|==)", first)
        if match is not None:
            requirements.setdefault(match.group("name").lower().replace("_", "-"), []).append(block)
    return {name: tuple(values) for name, values in requirements.items()}
