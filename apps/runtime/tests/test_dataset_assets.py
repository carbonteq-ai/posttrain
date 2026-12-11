"""The runtime admits an image dataset's packaged assets only when they match the lock byte for byte."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import pytest
from posttrain.common import ContractError
from posttrain.data import AssetRecord, DatasetLoadPlan, DatasetMaterialization, dataset_asset_root
from posttrain.data import load_materialized_dataset as load_dataset
from posttrain.data.assets import asset_list_digest, manifest_assets
from posttrain.execution import DatasetPackageLock
from posttrain.execution.job_package import _dataset_lock
from posttrain_runtime.execute import _verify_datasets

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
