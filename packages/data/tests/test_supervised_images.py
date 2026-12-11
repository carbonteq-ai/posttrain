"""Image content in supervised conversations: inline data URLs only, counted, and reported as a modality."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest
from posttrain.common import CatalogRef, JsonValue
from posttrain.data import (
    DatasetLoadPlan,
    PreferenceExample,
    SupervisedDataset,
    SupervisedExample,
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


def test_inline_images_survive_materialization_into_data_jsonl(tmp_path: Path) -> None:
    url = f"data:image/png;base64,{PNG}"
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "prompt.txt").write_text("Describe it.\n", encoding="utf-8")
    builder = tmp_path / "datasets" / "build.py"
    builder.parent.mkdir()
    builder.write_text(
        f"""def build():
    image = {{"type": "image_url", "image_url": {{"url": {url!r}}}}}
    return [{{"messages": [
        {{"role": "user", "content": [image, {{"type": "text", "text": "Describe it."}}]}},
        {{"role": "assistant", "content": "A red square."}},
    ]}}]
""",
        encoding="utf-8",
    )
    plan = decode_dataset_selection(
        CatalogRef("dataset", "datasets/images@1"),
        {
            "id": "datasets/images@1",
            "revision": "1",
            "kind": "supervised",
            "source": {
                "kind": "built",
                "builder": {"kind": "python-file", "path": "datasets/build.py", "callable": "build"},
                "inputs": ["data/prompt.txt"],
            },
            "format": {"kind": "messages"},
        },
        {},
    )
    assert isinstance(plan, DatasetLoadPlan)
    materialization = materialize_dataset(plan, state_dir=tmp_path / "state", project_root=tmp_path)
    source = resolve_dataset_source(plan, state_dir=tmp_path / "state", project_root=tmp_path)

    assert url in materialization.path.read_text(encoding="utf-8")
    assert isinstance(source, SupervisedDataset)
    assert source.modalities == ("text", "image")
    (part,) = message_image_parts(source.examples[0].messages[0])
    assert part["image_url"] == {"url": url}
