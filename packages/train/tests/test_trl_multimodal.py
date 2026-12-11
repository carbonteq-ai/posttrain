"""Image-and-text SFT: rendering keeps image inputs, the collator rebuilds them, LoRA stays on the language model.

The real-model tests use the pinned Qwen3.5-0.8B tokenizer, processor and config from the local Hugging Face cache
and a two-layer model built from that config, so they run on CPU in seconds. They skip when the cache is absent.
"""

from __future__ import annotations

import base64
import io
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from posttrain.common import ExecutionTarget, LocalArtifactRef, RunContext
from posttrain.common.variants import LFM_25_12B_THINKING, QWEN_35_08B
from posttrain.data import SupervisedDataset, SupervisedExample
from posttrain.train import (
    LFM25_RENDERER,
    QWEN35_RENDERER,
    LoRAUpdate,
    SFTRequest,
    SFTSettings,
    TrainingBinding,
    TrainingLoop,
    TrainingParallelism,
)


def data_url(color: str, size: tuple[int, int] = (64, 48)) -> str:
    image = pytest.importorskip("PIL.Image")
    buffer = io.BytesIO()
    image.new("RGB", size, color).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def image_example(example_id: str, color: str, *, trainable: tuple[int, ...] = (1,)) -> SupervisedExample:
    return SupervisedExample(
        example_id,
        (
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url(color)}},
                    {"type": "text", "text": "What colour is this image?"},
                ],
            },
            {"role": "assistant", "content": f"It is {color}."},
        ),
        trainable,
    )


def dataset(*examples: SupervisedExample) -> SupervisedDataset:
    return SupervisedDataset("images", "a" * 40, examples)


def test_run_sft_refuses_images_for_a_text_only_model_before_loading_anything(tmp_path: Path) -> None:
    from posttrain.train.backends.trl.sft import run_sft

    pytest.importorskip("PIL")
    target = ExecutionTarget("targets/test", "1", "cpu", placement={"world_size": 1})
    training = TrainingBinding(
        "training/test", "1", "trl@test", LFM25_RENDERER, LoRAUpdate(), target, TrainingParallelism()
    )
    data = dataset(image_example("example/red", "red"))
    request = SFTRequest(LFM_25_12B_THINKING, data, SFTSettings("lfm/sft", TrainingLoop(max_steps=1)), training)
    context = RunContext(
        project_id="projects/test",
        work_package_id="work-packages/test",
        run_id="runs/test",
        job_kind="train.sft",
        job_definition_version="1",
        workspace=tmp_path,
        observer=None,  # pyright: ignore[reportArgumentType] - never reached
    )

    with pytest.raises(ValueError, match="contains images, but model 'lfm2.5-1.2b-thinking' accepts text only"):
        run_sft(context, request, data, None, tmp_path)


@pytest.fixture(scope="module")
def tiny_qwen(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("renderers")
    pytest.importorskip("torchvision")
    pin = {"revision": QWEN_35_08B.base.revision, "local_files_only": True}
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(QWEN_35_08B.base.repo_id, **pin)
        processor = transformers.AutoProcessor.from_pretrained(QWEN_35_08B.base.repo_id, **pin)
        config = transformers.AutoConfig.from_pretrained(QWEN_35_08B.base.repo_id, **pin)
    except OSError:
        pytest.skip("the pinned Qwen3.5-0.8B tokenizer, processor and config are not cached")
    text, vision = config.text_config, config.vision_config
    text.num_hidden_layers, text.layer_types = 2, ["linear_attention", "full_attention"]
    text.hidden_size, text.intermediate_size, text.head_dim = 64, 128, 32
    text.num_attention_heads, text.num_key_value_heads = 2, 1
    text.linear_num_key_heads = text.linear_num_value_heads = 2
    text.linear_key_head_dim = text.linear_value_head_dim = 16
    vision.depth, vision.hidden_size, vision.num_heads = 1, 32, 2
    vision.intermediate_size, vision.out_hidden_size = 64, 64
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("tiny-qwen35")
    transformers.Qwen3_5ForConditionalGeneration(config).save_pretrained(path)
    return {"path": path, "tokenizer": tokenizer, "processor": processor}


def render(tiny_qwen: dict[str, Any], data: SupervisedDataset, *, max_length: int = 512, processor: Any = ...) -> Any:
    from posttrain.train.rendering import render_supervised

    chosen = tiny_qwen["processor"] if processor is ... else processor
    return render_supervised(
        tiny_qwen["tokenizer"], QWEN_35_08B, data, QWEN35_RENDERER, max_length=max_length, processor=chosen
    )


def test_image_tokens_are_inputs_never_labels(tiny_qwen: dict[str, Any]) -> None:
    # The user message is trainable too, so only the image placeholders separate "masked" from "supervised".
    (sample,) = render(tiny_qwen, dataset(image_example("example/red", "red", trainable=(0, 1))))

    assert sample.mm_token_type_ids is not None and len(sample.mm_token_type_ids) == len(sample.input_ids)
    assert len(sample.image_parts) == 1
    image_positions = [index for index, kind in enumerate(sample.mm_token_type_ids) if kind != 0]
    assert image_positions
    assert all(sample.labels[index] == -100 for index in image_positions)
    assert any(label != -100 for index, label in enumerate(sample.labels) if index not in image_positions)


def test_image_examples_are_refused_rather_than_truncated(tiny_qwen: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="image examples are never truncated"):
        render(tiny_qwen, dataset(image_example("example/red", "red")), max_length=16)


def test_images_without_a_processor_are_refused(tiny_qwen: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="requires the model processor"):
        render(tiny_qwen, dataset(image_example("example/red", "red")), processor=None)


def test_text_examples_render_identically_with_a_processor(tiny_qwen: dict[str, Any]) -> None:
    text = dataset(
        SupervisedExample(
            "example/text", ({"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}), (1,)
        )
    )
    (plain,) = render(tiny_qwen, text, processor=None)
    (with_processor,) = render(tiny_qwen, text)

    assert with_processor == plain
    assert plain.mm_token_type_ids is None and plain.image_parts == ()


def collate(tiny_qwen: dict[str, Any], samples: Any) -> dict[str, Any]:
    import inspect

    import transformers
    from posttrain.train.backends.trl.multimodal import MULTIMODAL_KEY, MultimodalSFTCollator

    rendered = {f"train:{index}": sample for index, sample in enumerate(samples)}
    collator = MultimodalSFTCollator(
        rendered,
        tiny_qwen["processor"].image_processor,
        tiny_qwen["tokenizer"].pad_token_id,
        inspect.signature(transformers.Qwen3_5ForConditionalGeneration.forward).parameters,
    )
    return collator([{MULTIMODAL_KEY: key} for key in rendered])


def test_collator_rebuilds_the_renderer_image_tensors_in_order(tiny_qwen: dict[str, Any]) -> None:
    import torch
    from posttrain.train.rendering import create_renderer
    from renderers import build_training_sample

    examples = (image_example("example/red", "red"), image_example("example/blue", "blue"))
    samples = render(tiny_qwen, dataset(*examples))
    batch = collate(tiny_qwen, samples)

    renderer = create_renderer(tiny_qwen["tokenizer"], QWEN_35_08B, QWEN35_RENDERER, processor=tiny_qwen["processor"])
    expected = [
        build_training_sample(
            renderer, example.message_records(), role_to_mask=lambda _message: False
        ).multi_modal_data.mm_items["image"][0]
        for example in examples
    ]
    assert torch.equal(batch["pixel_values"], torch.cat([torch.as_tensor(item["pixel_values"]) for item in expected]))
    assert torch.equal(
        batch["image_grid_thw"], torch.cat([torch.as_tensor(item["image_grid_thw"]) for item in expected])
    )
    assert batch["input_ids"].shape == batch["labels"].shape == batch["mm_token_type_ids"].shape
    assert batch["attention_mask"].sum(dim=1).tolist() == [len(sample.input_ids) for sample in samples]


def test_multimodal_lora_adapts_only_the_language_model(tiny_qwen: dict[str, Any]) -> None:
    peft = pytest.importorskip("peft")
    import transformers
    from posttrain.train.backends.trl.multimodal import language_model_exclusion

    base = transformers.AutoModelForMultimodalLM.from_pretrained(tiny_qwen["path"])
    adapted = peft.get_peft_model(
        base, peft.LoraConfig(r=2, target_modules="all-linear", exclude_modules=language_model_exclusion(base))
    )
    names = [name for name, _ in adapted.named_parameters() if "lora_" in name]

    assert names
    assert all(".language_model." in name for name in names)
    assert not any(".visual." in name for name in names)


def test_two_sft_steps_train_on_images_and_the_adapter_reloads(tiny_qwen: dict[str, Any], tmp_path: Path) -> None:
    import inspect
    import math

    peft = pytest.importorskip("peft")
    datasets = pytest.importorskip("datasets")
    trl = pytest.importorskip("trl")
    import transformers
    from posttrain.train.backends.trl.common import load_peft_adapter
    from posttrain.train.backends.trl.multimodal import (
        MULTIMODAL_KEY,
        MultimodalSFTCollator,
        language_model_exclusion,
    )

    samples = render(tiny_qwen, dataset(image_example("example/red", "red"), image_example("example/blue", "blue")))
    rendered = {f"train:{index}": sample for index, sample in enumerate(samples)}
    rows = [
        {
            "example_id": sample.id,
            "input_ids": list(sample.input_ids),
            "labels": list(sample.labels),
            MULTIMODAL_KEY: key,
        }
        for key, sample in rendered.items()
    ]
    base = transformers.AutoModelForMultimodalLM.from_pretrained(tiny_qwen["path"])
    model = peft.get_peft_model(
        base, peft.LoraConfig(r=2, target_modules="all-linear", exclude_modules=language_model_exclusion(base))
    )
    collator = MultimodalSFTCollator(
        rendered,
        tiny_qwen["processor"].image_processor,
        tiny_qwen["tokenizer"].pad_token_id,
        inspect.signature(model.get_base_model().forward).parameters,
    )
    trainer = trl.SFTTrainer(
        model=model,
        args=trl.SFTConfig(
            output_dir=str(tmp_path / "out"),
            max_steps=2,
            per_device_train_batch_size=2,
            learning_rate=1e-3,
            report_to=[],
            use_cpu=True,
            save_strategy="no",
            dataset_kwargs={"skip_prepare_dataset": True},
            remove_unused_columns=False,
            packing=False,
        ),
        train_dataset=datasets.Dataset.from_list(rows),
        processing_class=tiny_qwen["tokenizer"],
        data_collator=collator,
    )
    output = trainer.train()
    model.save_pretrained(tmp_path / "adapter")

    assert math.isfinite(output.training_loss)
    variant = replace(QWEN_35_08B, artifact=LocalArtifactRef(tmp_path / "adapter", "a" * 64), form="adapter")
    reloaded = load_peft_adapter(
        transformers.AutoModelForMultimodalLM.from_pretrained(tiny_qwen["path"]),
        variant,
        {"PeftModel": peft.PeftModel},
        trainable=False,
    )
    assert any("lora_" in name for name, _ in reloaded.named_parameters())
