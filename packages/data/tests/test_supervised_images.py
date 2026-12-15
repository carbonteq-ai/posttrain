"""Image content in supervised conversations: inline data URLs only, counted, and reported as a modality."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import pytest
from posttrain.common import CatalogRef, ContractError, JsonValue
from posttrain.data import (
    DatasetLoadPlan,
    PreferenceExample,
    SupervisedDataset,
    SupervisedExample,
    dataset_asset_root,
    decode_dataset_selection,
    materialize_dataset,
    message_image_parts,
    resolve_dataset_source,
)

# A 1x1 PNG; the data contract checks the URL shape and base64, not the image itself.
PNG = base64.b64encode(
    bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
        "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
    )
).decode()


def image_part(url: str) -> dict[str, JsonValue]:
    return {"type": "image_url", "image_url": {"url": url}}


def example(content: JsonValue, example_id: str = "example/image") -> SupervisedExample:
    return SupervisedExample(
        example_id,
        ({"role": "user", "content": content}, {"role": "assistant", "content": "A red square."}),
        (1,),
    )


def test_inline_image_is_accepted_counted_and_reported() -> None:
    content = [image_part(f"data:image/png;base64,{PNG}"), {"type": "text", "text": "Describe it."}]
    with_image = example(content)
    text_only = example("Describe a red square.", "example/text")

    assert with_image.image_count == 1
    assert text_only.image_count == 0
    assert len(message_image_parts(with_image.messages[0])) == 1
    assert SupervisedDataset("images", "a" * 40, (with_image, text_only)).modalities == ("text", "image")
    assert SupervisedDataset("text", "a" * 40, (text_only,)).modalities == ("text",)


@pytest.mark.parametrize(
    "part",
    [
        image_part("https://example.com/page.png"),
        image_part("/data/page.png"),
        image_part("posttrain-asset:sha256:not-a-digest"),
        image_part("data:text/plain;base64,aGVsbG8="),
        {"type": "image", "image": "page.png"},
    ],
)
def test_images_that_are_not_inline_data_urls_are_refused(part: dict[str, JsonValue]) -> None:
    with pytest.raises(ValueError, match="base64 data:image"):
        example([part, {"type": "text", "text": "Describe it."}])


def test_preference_examples_apply_the_same_image_rule() -> None:
    with pytest.raises(ValueError, match="base64 data:image"):
        PreferenceExample(
            "pair/image",
            ({"role": "user", "content": [image_part("https://example.com/a.png")]},),
            ({"role": "assistant", "content": "A"},),
            ({"role": "assistant", "content": "B"},),
        )


def built_plan(tmp_path: Path, builder_body: str, *, name: str = "images") -> DatasetLoadPlan:
    """A typed built dataset whose builder module lives in the project at ``tmp_path``."""

    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "data" / "prompt.txt").write_text("Describe it.\n", encoding="utf-8")
    (tmp_path / f"build_{name}.py").write_text(builder_body, encoding="utf-8")
    plan = decode_dataset_selection(
        CatalogRef("dataset", f"datasets/{name}@1"),
        {
            "id": f"datasets/{name}@1",
            "revision": "1",
            "kind": "supervised",
            "source": {
                "kind": "built",
                "builder": {"kind": "python", "target": f"build_{name}:build", "timeout_seconds": 60},
                "inputs": {"prompt": {"kind": "local", "path": "data/prompt.txt"}},
            },
            "format": {"kind": "messages"},
        },
        {},
    )
    assert isinstance(plan, DatasetLoadPlan)
    return plan


ROW = """def row(url):
    image = {"type": "image_url", "image_url": {"url": url}}
    return {"messages": [
        {"role": "user", "content": [image, {"type": "text", "text": "Describe it."}]},
        {"role": "assistant", "content": "A red square."},
    ]}
"""


def test_builder_images_become_content_addressed_assets(tmp_path: Path) -> None:
    png = base64.b64decode(PNG)
    plan = built_plan(
        tmp_path,
        ROW
        + f"""
import base64

def build(context):
    page = context.workspace / "pages" / "page-1.png"
    page.parent.mkdir(parents=True)
    page.write_bytes(base64.b64decode({PNG!r}))
    # The same image twice, once as a workspace file and once inline: stored once.
    return [row(page.as_uri()), row("data:image/png;base64,{PNG}")]
""",
    )
    materialization = materialize_dataset(plan, state_dir=tmp_path / "state", project_root=tmp_path)
    digest = hashlib.sha256(png).hexdigest()
    root = materialization.path.parent

    assert sorted(path.name for path in root.iterdir()) == ["assets", "data.jsonl", "manifest.json"]
    assert (root / "assets" / digest).read_bytes() == png
    assert [path.name for path in (root / "assets").iterdir()] == [digest]
    assert PNG not in materialization.path.read_text(encoding="utf-8")
    manifest = json.loads(materialization.manifest_path.read_text(encoding="utf-8"))
    assert manifest["assets"]["count"] == 1 and manifest["assets"]["files"] == [{"sha256": digest, "size": len(png)}]

    source = resolve_dataset_source(plan, state_dir=tmp_path / "state", project_root=tmp_path)
    assert isinstance(source, SupervisedDataset)
    assert source.modalities == ("text", "image")
    (part,) = message_image_parts(source.examples[0].messages[0])
    assert part["image_url"] == {"url": f"posttrain-asset:sha256:{digest}"}
    assert dataset_asset_root(source.metadata) == root / "assets"


def test_text_datasets_keep_their_manifest_without_assets(tmp_path: Path) -> None:
    plan = built_plan(
        tmp_path,
        """def build(context):
    return [{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}]}]
""",
        name="text",
    )
    materialization = materialize_dataset(plan, state_dir=tmp_path / "state", project_root=tmp_path)

    assert "assets" not in json.loads(materialization.manifest_path.read_text(encoding="utf-8"))
    assert not (materialization.path.parent / "assets").exists()


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("return [row('file:///etc/hostname')]", "outside the builder workspace"),
        (
            "target = context.workspace / 'real.png'\n    target.write_bytes(b'x')\n"
            "    link = context.workspace / 'link.png'\n    link.symlink_to(target)\n"
            "    return [row(link.as_uri())]",
            "not a regular file",
        ),
        ("return [row('https://example.com/page.png')]", "base64 data:image URLs, or file:// URLs"),
    ],
)
def test_builder_images_must_be_workspace_files_or_data_urls(tmp_path: Path, body: str, message: str) -> None:
    plan = built_plan(tmp_path, ROW + f"\ndef build(context):\n    {body}\n", name="bad")
    with pytest.raises(ContractError, match=message):
        materialize_dataset(plan, state_dir=tmp_path / "state", project_root=tmp_path)


def test_a_cached_dataset_with_a_missing_asset_is_refused(tmp_path: Path) -> None:
    plan = built_plan(tmp_path, ROW + f"\ndef build(context):\n    return [row('data:image/png;base64,{PNG}')]\n")
    materialization = materialize_dataset(plan, state_dir=tmp_path / "state", project_root=tmp_path)
    for asset in (materialization.path.parent / "assets").iterdir():
        asset.unlink()

    with pytest.raises(ContractError, match="asset is missing or changed"):
        materialize_dataset(plan, state_dir=tmp_path / "state", project_root=tmp_path)


def test_a_dataset_built_in_a_job_names_its_own_asset_directory(tmp_path: Path) -> None:
    from posttrain.data import ASSET_ROOT_METADATA, AssetWriter

    writer = AssetWriter(tmp_path / "job-assets")
    url = writer.add(base64.b64decode(PNG))
    data = SupervisedDataset(
        "in-job",
        "a" * 40,
        (example([{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "Describe it."}]),),
        metadata={ASSET_ROOT_METADATA: str(tmp_path / "job-assets")},
    )

    assert writer.add(base64.b64decode(PNG)) == url  # stored once
    assert dataset_asset_root(data.metadata) == tmp_path / "job-assets"
    assert (tmp_path / "job-assets" / url.rsplit(":", 1)[1]).read_bytes() == base64.b64decode(PNG)
