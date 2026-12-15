"""The runtime admits an image dataset's packaged assets only when they match the lock byte for byte."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from posttrain.common import ContractError
from posttrain.data import (
    AssetRecord,
    BuiltDatasetSource,
    DatasetLoadPlan,
    DatasetMaterialization,
    LocalDatasetInput,
    PythonDatasetBuilder,
    SupervisedDataset,
    dataset_asset_root,
    message_image_parts,
    resolve_asset_url,
)
from posttrain.data import load_materialized_dataset as load_dataset
from posttrain.data.assets import asset_list_digest, image_part_url, manifest_assets
from posttrain.execution import DatasetPackageLock
from posttrain.execution.job_package import _dataset_lock
from posttrain.execution_pack import DatasetPackRequest, ImmutableDatasetPackager
from posttrain.work import JobRuntime
from posttrain.work.runner import ResolvedSeat
from posttrain_runtime.execute import _configure_runtime, _verify_datasets

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
)
DIGEST = hashlib.sha256(PNG).hexdigest()
DATASET = "datasets/sft/locked"


class _Manifest:
    """The one attribute ``_verify_datasets`` reads from a job manifest."""

    def __init__(self, lock: DatasetPackageLock) -> None:
        self.datasets = (lock,)


def _package(root: Path) -> DatasetPackageLock:
    dataset = root / DATASET
    (dataset / "assets").mkdir(parents=True)
    (dataset / "assets" / DIGEST).write_bytes(PNG)
    row = {
        "id": "rows/000000",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"posttrain-asset:sha256:{DIGEST}"}},
                    {"type": "text", "text": "Describe it."},
                ],
            },
            {"role": "assistant", "content": "A red square."},
        ],
        "trainable_message_indices": [1],
    }
    data = (json.dumps(row, sort_keys=True) + "\n").encode("utf-8")
    (dataset / "data.jsonl").write_bytes(data)
    records = [AssetRecord(DIGEST, len(PNG))]
    manifest = {
        "schema_version": 1,
        "selection_id": "datasets/runtime@1",
        "selection_revision": "1",
        "dataset_revision": "locked",
        "source_kind": "jsonl",
        "content_sha256": hashlib.sha256(data).hexdigest(),
        "examples": 1,
        "data": "data.jsonl",
        "assets": manifest_assets(records),
    }
    (dataset / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return DatasetPackageLock(
        seat_name="dataset",
        selection_id="datasets/runtime@1",
        selection_revision="1",
        dataset_revision="locked",
        kind="supervised",
        schema_version=1,
        digest=manifest["content_sha256"],
        package_path=f"{DATASET}/data.jsonl",
        manifest_path=f"{DATASET}/manifest.json",
        size_bytes=len(data),
        num_records=1,
        assets_path=f"{DATASET}/assets",
        assets_digest=asset_list_digest(records),
        assets_count=1,
        assets_bytes=len(PNG),
    )


def _verify(root: Path, lock: DatasetPackageLock) -> object:
    return _verify_datasets(root, _Manifest(lock))  # pyright: ignore[reportArgumentType]


def test_packaged_assets_are_admitted_and_load_from_the_package(tmp_path: Path) -> None:
    lock = _package(tmp_path)

    assert set(_verify(tmp_path, lock)) == {"dataset"}  # pyright: ignore[reportArgumentType]
    plan = DatasetLoadPlan(
        id="datasets/runtime@1",
        revision="1",
        kind="supervised",
        source={"kind": "jsonl", "path": "data.jsonl"},
        format="messages",
    )
    dataset = load_dataset(
        plan,
        DatasetMaterialization(
            selection_id=plan.id,
            selection_revision=plan.revision,
            source_kind=plan.source_kind,
            path=tmp_path / DATASET / "data.jsonl",
            manifest_path=tmp_path / DATASET / "manifest.json",
            content_sha256=lock.digest,
            examples=1,
            created=False,
        ),
    )
    assert dataset.modalities == ("text", "image")  # pyright: ignore[reportAttributeAccessIssue]
    root = dataset_asset_root(dataset.metadata)
    assert root is not None and (root / DIGEST).read_bytes() == PNG


def _tamper(root: Path) -> None:
    (root / DATASET / "assets" / DIGEST).write_bytes(PNG + b"x")


def _delete(root: Path) -> None:
    (root / DATASET / "assets" / DIGEST).unlink()


def _extra(root: Path) -> None:
    (root / DATASET / "assets" / ("0" * 64)).write_bytes(b"rogue")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_tamper, "asset differs from its digest"),
        (_delete, "dataset files differ from the manifest"),
        (_extra, "dataset files differ from the manifest"),
    ],
)
def test_changed_missing_or_extra_assets_are_refused(
    tmp_path: Path, change: Callable[[Path], None], message: str
) -> None:
    lock = _package(tmp_path)
    change(tmp_path)

    with pytest.raises(ContractError, match=message):
        _verify(tmp_path, lock)


def test_a_manifest_listing_other_assets_than_the_lock_is_refused(tmp_path: Path) -> None:
    lock = _package(tmp_path)
    manifest_path = tmp_path / DATASET / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["assets"] = manifest_assets([AssetRecord("0" * 64, 5)])
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ContractError, match="asset list differs from its lock"):
        _verify(tmp_path, lock)


def test_job_manifests_round_trip_the_asset_fields() -> None:
    lock = _package_lock_only()
    payload = lock.to_payload()

    assert payload["assets_count"] == 1
    # Job manifests parse their dataset locks with this function.
    assert _dataset_lock(payload) == lock


def _package_lock_only() -> DatasetPackageLock:
    records = [AssetRecord(DIGEST, len(PNG))]
    return DatasetPackageLock(
        seat_name="dataset",
        selection_id="datasets/runtime@1",
        selection_revision="1",
        dataset_revision="locked",
        kind="supervised",
        schema_version=1,
        digest="a" * 64,
        package_path=f"{DATASET}/data.jsonl",
        manifest_path=f"{DATASET}/manifest.json",
        size_bytes=10,
        assets_path=f"{DATASET}/assets",
        assets_digest=asset_list_digest(records),
        assets_count=1,
        assets_bytes=len(PNG),
    )


BUILDER = f"""
import base64

PNG = {PNG!r}


def build(ctx):
    # One page as a workspace file, and the same page inline with trailing bytes so it is a second, distinct asset.
    page = ctx.workspace / "page.png"
    page.write_bytes(PNG)
    inline = "data:image/png;base64," + base64.b64encode(PNG + b"second").decode()
    for row in ctx.records("raw"):
        images = [page.as_uri(), inline][: row["pages"]]
        content = [{{"type": "image_url", "image_url": {{"url": url}}}} for url in images]
        yield {{
            "messages": [
                {{"role": "user", "content": [*content, {{"type": "text", "text": "Read it."}}]}},
                {{"role": "assistant", "content": "ok"}},
            ]
        }}
"""


def test_a_job_reads_the_images_the_packager_wrote(tmp_path: Path) -> None:
    """Pack two image datasets for real, then verify and load them the way a worker does."""

    (tmp_path / "builder.py").write_text(BUILDER, encoding="utf-8")
    (tmp_path / "train.jsonl").write_text('{"pages": 1}\n{"pages": 2}\n', encoding="utf-8")
    (tmp_path / "validation.jsonl").write_text('{"pages": 2}\n', encoding="utf-8")
    plans = {
        seat: DatasetLoadPlan(
            id=f"datasets/pages-{seat}@1",
            revision="1",
            kind="supervised",
            source=BuiltDatasetSource(
                builder=PythonDatasetBuilder("builder:build"), inputs={"raw": LocalDatasetInput(f"{seat}.jsonl")}
            ),
            format="messages",
        )
        for seat in ("train", "validation")
    }
    root = (tmp_path / "package").resolve()
    packed = ImmutableDatasetPackager(
        state_dir=(tmp_path / "state").resolve(),
        project_root=tmp_path.resolve(),
        code_snapshot_digest="c" * 64,
        dependency_lock_digest="d" * 64,
    ).package([DatasetPackRequest(seat, plan) for seat, plan in plans.items()], output_root=root)
    # The worker only has the job manifest's JSON and the package directory.
    locks = tuple(_dataset_lock(json.loads(json.dumps(lock.to_payload()))) for lock in packed.locks)
    (tmp_path / "state").rename(tmp_path / "state-of-the-packing-machine")

    manifest = MagicMock(datasets=locks)
    package = SimpleNamespace(root=root, manifest=manifest, datasets=_verify_datasets(root, manifest))
    runtime = _configure_runtime(
        JobRuntime(MagicMock(), {}),
        package,  # pyright: ignore[reportArgumentType]
        MagicMock(target={}),
    )
    assert runtime.seat_resolver is not None
    pages = {}
    for seat, plan in plans.items():
        dataset = runtime.seat_resolver(ResolvedSeat(seat, plan, None, "project"))
        assert isinstance(dataset, SupervisedDataset)
        assert dataset.modalities == ("text", "image")
        asset_root = dataset_asset_root(dataset.metadata)
        assert asset_root is not None and asset_root.is_relative_to(root)
        pages[seat] = [
            [
                Path(resolve_asset_url(str(image_part_url(part)), asset_root).removeprefix("file://")).read_bytes()
                for message in example.message_records()
                for part in message_image_parts(message)
            ]
            for example in dataset.examples
        ]
    assert pages == {"train": [[PNG], [PNG, PNG + b"second"]], "validation": [[PNG, PNG + b"second"]]}
