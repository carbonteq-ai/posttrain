"""Image-and-text SFT: rendering keeps image inputs, the collator rebuilds them, LoRA stays on the language model.

The real-model tests use the pinned Qwen3.5-0.8B and Gemma 4 E2B tokenizers, processors and configs from the local
Hugging Face cache and two-layer models built from those configs, so they run on CPU in seconds. They skip when the
cache is absent.
"""

from __future__ import annotations

import base64
import inspect
import io
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from posttrain.common import ExecutionTarget, LocalArtifactRef, ModelVariant, RunContext
from posttrain.common.variants import GEMMA_4_12B_IT, GEMMA_4_E2B_IT, LFM_25_12B_THINKING, QWEN_35_08B
from posttrain.data import SupervisedDataset, SupervisedExample
from posttrain.train import (
    GEMMA4_RENDERER,
    LFM25_RENDERER,
    QWEN35_RENDERER,
    LoRAUpdate,
    QLoRAUpdate,
    SFTRequest,
    SFTSettings,
    TrainingBinding,
    TrainingLoop,
    TrainingParallelism,
)
from posttrain.train.profiles import TrainingRenderer

TARGET = ExecutionTarget("targets/test", "1", "cpu", placement={"world_size": 1})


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


def request(
    model: ModelVariant, renderer: TrainingRenderer, data: SupervisedDataset, update: Any, loop: TrainingLoop
) -> SFTRequest:
    training = TrainingBinding("training/test", "1", "trl@test", renderer, update, TARGET, TrainingParallelism())
    return SFTRequest(model, data, SFTSettings("test/sft", loop), training)


def context(tmp_path: Path) -> RunContext:
    return RunContext(
        project_id="projects/test",
        work_package_id="work-packages/test",
        run_id="runs/test",
        job_kind="train.sft",
        job_definition_version="1",
        workspace=tmp_path,
        observer=None,  # pyright: ignore[reportArgumentType] - never reached
    )


@pytest.mark.parametrize(
    ("model", "renderer", "update", "message"),
    [
        (LFM_25_12B_THINKING, LFM25_RENDERER, LoRAUpdate(), "accepts text only"),
        (QWEN_35_08B, QWEN35_RENDERER, QLoRAUpdate(), "LoRA updates only"),
    ],
)
def test_run_sft_refuses_unsupported_image_training_before_loading_anything(
    tmp_path: Path, model: ModelVariant, renderer: TrainingRenderer, update: Any, message: str
) -> None:
    from posttrain.train.backends.trl.sft import run_sft

    pytest.importorskip("PIL")
    data = dataset(image_example("example/red", "red"))
    with pytest.raises(ValueError, match=message):
        run_sft(
            context(tmp_path), request(model, renderer, data, update, TrainingLoop(max_steps=1)), data, None, tmp_path
        )


def test_a_job_image_without_the_processor_dependencies_is_named() -> None:
    from posttrain.train.backends.trl.common import load_processor

    class AutoProcessor:
        @staticmethod
        def from_pretrained(*_args: Any, **_kwargs: Any) -> Any:
            raise ImportError("Qwen3VLVideoProcessor requires the Torchvision library")

    with pytest.raises(RuntimeError, match="Qwen3.5 and Gemma 4 need torchvision"):
        load_processor(QWEN_35_08B, {"AutoProcessor": AutoProcessor})


def _shrink_qwen(transformers: Any, config: Any) -> Any:
    text, vision = config.text_config, config.vision_config
    text.num_hidden_layers, text.layer_types = 2, ["linear_attention", "full_attention"]
    text.hidden_size, text.intermediate_size, text.head_dim = 64, 128, 32
    text.num_attention_heads, text.num_key_value_heads = 2, 1
    text.linear_num_key_heads = text.linear_num_value_heads = 2
    text.linear_key_head_dim = text.linear_value_head_dim = 16
    vision.depth, vision.hidden_size, vision.num_heads = 1, 32, 2
    vision.intermediate_size, vision.out_hidden_size = 64, 64
    return transformers.Qwen3_5ForConditionalGeneration(config)


def _shrink_gemma(transformers: Any, config: Any) -> Any:
    real = config.to_dict()
    text, vision = real["text_config"], real["vision_config"]
    tokens = {key: value for key, value in real.items() if key.endswith("token_id") and isinstance(value, int)}
    for special in ("pad_token_id", "bos_token_id"):
        tokens.pop(special, None)
    tiny = transformers.Gemma4Config(
        text_config={
            "vocab_size": text["vocab_size"],
            "hidden_size": 64,
            "intermediate_size": 96,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window": 64,
            "vocab_size_per_layer_input": text.get("vocab_size_per_layer_input", text["vocab_size"]),
            "hidden_size_per_layer_input": 8,
            "num_kv_shared_layers": 0,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "patch_size": vision["patch_size"],
            "pooling_kernel_size": vision.get("pooling_kernel_size", 3),
            "position_embedding_size": vision.get("position_embedding_size", 10240),
        },
        audio_config=None,
        **tokens,
    )
    return transformers.Gemma4ForConditionalGeneration(tiny)


FAMILIES = {
    "qwen3.5": (QWEN_35_08B, QWEN35_RENDERER, _shrink_qwen),
    "gemma4": (GEMMA_4_E2B_IT, GEMMA4_RENDERER, _shrink_gemma),
}


@pytest.fixture(scope="module", params=sorted(FAMILIES))
def tiny(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("renderers")
    pytest.importorskip("torchvision")
    model, renderer, shrink = FAMILIES[request.param]
    pin = {"revision": model.base.revision, "local_files_only": True}
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(model.base.repo_id, **pin)
        processor = transformers.AutoProcessor.from_pretrained(model.base.repo_id, **pin)
        config = transformers.AutoConfig.from_pretrained(model.base.repo_id, **pin)
    except OSError:
        pytest.skip(f"the pinned {model.base.repo_id} tokenizer, processor and config are not cached")
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp(f"tiny-{request.param}")
    shrink(transformers, config).save_pretrained(path)
    return {"model": model, "renderer": renderer, "path": path, "tokenizer": tokenizer, "processor": processor}


def render(tiny: dict[str, Any], data: SupervisedDataset, *, max_length: int = 512, processor: Any = ...) -> Any:
    from posttrain.train.rendering import render_supervised

    chosen = tiny["processor"] if processor is ... else processor
    return render_supervised(
        tiny["tokenizer"], tiny["model"], data, tiny["renderer"], max_length=max_length, processor=chosen
    )


def test_image_tokens_are_inputs_never_labels(tiny: dict[str, Any]) -> None:
    # The user message is trainable too, so only the image placeholders separate "masked" from "supervised".
    (sample,) = render(tiny, dataset(image_example("example/red", "red", trainable=(0, 1))))

    assert sample.mm_token_type_ids is not None and len(sample.mm_token_type_ids) == len(sample.input_ids)
    assert len(sample.image_parts) == 1
    image_positions = [index for index, kind in enumerate(sample.mm_token_type_ids) if kind != 0]
    assert image_positions
    assert all(sample.labels[index] == -100 for index in image_positions)
    assert any(label != -100 for index, label in enumerate(sample.labels) if index not in image_positions)


def test_image_examples_are_refused_rather_than_truncated(tiny: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="image examples are never truncated"):
        render(tiny, dataset(image_example("example/red", "red")), max_length=16)


def test_images_without_a_processor_are_refused(tiny: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="requires the model processor"):
        render(tiny, dataset(image_example("example/red", "red")), processor=None)


def test_text_examples_render_identically_with_a_processor(tiny: dict[str, Any]) -> None:
    text = dataset(
        SupervisedExample(
            "example/text", ({"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}), (1,)
        )
    )
    (plain,) = render(tiny, text, processor=None)
    (with_processor,) = render(tiny, text)

    assert with_processor == plain
    assert plain.mm_token_type_ids is None and plain.image_parts == ()


def collator(tiny: dict[str, Any], samples: Any) -> Any:
    import transformers
    from posttrain.train.backends.trl.multimodal import MultimodalSFTCollator

    rendered = {f"train:{index}": sample for index, sample in enumerate(samples)}
    model_class = transformers.AutoModelForMultimodalLM.from_pretrained(tiny["path"]).__class__
    return MultimodalSFTCollator(
        rendered,
        tiny["processor"].image_processor,
        tiny["tokenizer"].pad_token_id,
        inspect.signature(model_class.forward).parameters,
    )


def test_collator_rebuilds_the_renderer_image_tensors_in_order(tiny: dict[str, Any]) -> None:
    import torch
    from posttrain.train.backends.trl.multimodal import MULTIMODAL_KEY
    from posttrain.train.rendering import create_renderer
    from renderers import build_training_sample

    examples = (image_example("example/red", "red"), image_example("example/blue", "blue"))
    samples = render(tiny, dataset(*examples))
    batch = collator(tiny, samples)([{MULTIMODAL_KEY: f"train:{index}"} for index in range(len(samples))])

    renderer = create_renderer(tiny["tokenizer"], tiny["model"], tiny["renderer"], processor=tiny["processor"])
    expected = []
    for example in examples:
        media = build_training_sample(
            renderer, cast(list[Any], example.message_records()), role_to_mask=lambda _message: False
        ).multi_modal_data
        assert media is not None
        expected.append(media.mm_items["image"][0])
    for name in expected[0]:
        assert torch.equal(batch[name], torch.cat([torch.as_tensor(item[name]) for item in expected])), name
    assert batch["input_ids"].shape == batch["labels"].shape == batch["mm_token_type_ids"].shape
    assert batch["attention_mask"].sum(dim=1).tolist() == [len(sample.input_ids) for sample in samples]


def test_collator_refuses_images_that_do_not_fill_their_placeholders(tiny: dict[str, Any]) -> None:
    from posttrain.train.backends.trl.multimodal import MULTIMODAL_KEY

    (sample,) = render(tiny, dataset(image_example("example/red", "red")))
    # The same placeholders, but a square image: its features no longer fit them.
    resized = replace(sample, image_parts=({"type": "image_url", "image_url": {"url": data_url("red", (512, 512))}},))
    with pytest.raises(ValueError, match="image placeholder tokens but its images produce"):
        collator(tiny, (resized,))([{MULTIMODAL_KEY: "train:0"}])


def test_multimodal_lora_adapts_only_the_language_model(tiny: dict[str, Any]) -> None:
    peft = pytest.importorskip("peft")
    import transformers
    from posttrain.train.backends.trl.multimodal import language_model_exclusion

    base = transformers.AutoModelForMultimodalLM.from_pretrained(tiny["path"])
    adapted = peft.get_peft_model(
        base, peft.LoraConfig(r=2, target_modules="all-linear", exclude_modules=language_model_exclusion(base))
    )
    names = [name for name, _ in adapted.named_parameters() if "lora_" in name]

    assert names
    assert all(".language_model." in name for name in names)
    assert not any(".vision" in name or ".visual." in name or ".audio" in name for name in names)


def test_language_model_exclusion_finds_the_gemma_4_12b_unified_decoder() -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from posttrain.train.backends.trl.multimodal import language_model_exclusion

    try:
        config = transformers.AutoConfig.from_pretrained(
            GEMMA_4_12B_IT.base.repo_id, revision=GEMMA_4_12B_IT.base.revision, local_files_only=True
        )
    except OSError:
        pytest.skip("the pinned Gemma 4 12B config is not cached")
    with torch.device("meta"):
        model = transformers.AutoModelForMultimodalLM.from_config(config)
    pattern = language_model_exclusion(model)
    import re

    kept = [name for name, module in model.named_modules() if not re.fullmatch(pattern, name) and name]
    assert type(model).__name__ == "Gemma4UnifiedForConditionalGeneration"
    assert kept and all(".language_model" in f".{name}" for name in kept)


def test_two_sft_steps_with_run_sft_arguments_train_on_images_and_reload(tiny: dict[str, Any], tmp_path: Path) -> None:
    peft = pytest.importorskip("peft")
    datasets = pytest.importorskip("datasets")
    trl = pytest.importorskip("trl")
    import transformers
    from posttrain.train.backends.trl.common import load_peft_adapter
    from posttrain.train.backends.trl.multimodal import MULTIMODAL_KEY, language_model_exclusion
    from posttrain.train.backends.trl.sft import _multimodal_batching, _sft_arguments

    data = dataset(image_example("example/red", "red"), image_example("example/blue", "blue"))
    loop = TrainingLoop(max_steps=2, per_device_batch_size=2, learning_rate=1e-3, checkpoint_steps=0)
    assert loop.gradient_checkpointing  # the default run_sft trains with
    sft_request = request(tiny["model"], tiny["renderer"], data, LoRAUpdate(rank=2, alpha=4), loop)
    samples = render(tiny, data)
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
    base = transformers.AutoModelForMultimodalLM.from_pretrained(tiny["path"])
    model = peft.get_peft_model(
        base,
        peft.LoraConfig(r=2, lora_alpha=4, target_modules="all-linear", exclude_modules=language_model_exclusion(base)),
    )
    arguments = _sft_arguments(sft_request, tmp_path / "out")
    data_collator = _multimodal_batching(arguments, rendered, tiny["processor"], tiny["tokenizer"], model)
    arguments.update(use_cpu=True, bf16=False, dataloader_pin_memory=False)  # CPU-only differences from a GPU job
    trainer = trl.SFTTrainer(
        model=model,
        args=trl.SFTConfig(**arguments),
        train_dataset=datasets.Dataset.from_list(rows),
        processing_class=tiny["tokenizer"],
        data_collator=data_collator,
    )
    output = trainer.train()
    model.save_pretrained(tmp_path / "adapter")

    assert math.isfinite(output.training_loss)
    variant = replace(tiny["model"], artifact=LocalArtifactRef(tmp_path / "adapter", "a" * 64), form="adapter")
    reloaded = load_peft_adapter(
        transformers.AutoModelForMultimodalLM.from_pretrained(tiny["path"]),
        variant,
        {"PeftModel": peft.PeftModel},
        trainable=False,
    )
    assert any("lora_" in name for name, _ in reloaded.named_parameters())


def asset_dataset(tmp_path: Path, color: str) -> SupervisedDataset:
    """An image example stored as a packaged asset, the way a materialized dataset holds it."""

    import hashlib

    url = data_url(color)
    image_bytes = base64.b64decode(url.partition(",")[2])
    digest = hashlib.sha256(image_bytes).hexdigest()
    (tmp_path / "assets").mkdir(exist_ok=True)
    (tmp_path / "assets" / digest).write_bytes(image_bytes)
    example = image_example(f"example/{color}", color)
    messages = [dict(message) for message in example.messages]
    messages[0] = {
        **messages[0],
        "content": [
            {"type": "image_url", "image_url": {"url": f"posttrain-asset:sha256:{digest}"}},
            {"type": "text", "text": "What colour is this image?"},
        ],
    }
    return SupervisedDataset(
        "assets",
        "a" * 40,
        (SupervisedExample(example.id, tuple(messages), (1,)),),
        metadata={"materialized_path": str(tmp_path / "data.jsonl")},
    )


def test_packaged_asset_images_render_and_collate_like_inline_ones(tiny: dict[str, Any], tmp_path: Path) -> None:
    import torch
    from posttrain.train.backends.trl.multimodal import MULTIMODAL_KEY

    (from_asset,) = render(tiny, asset_dataset(tmp_path, "red"))
    (inline,) = render(tiny, dataset(image_example("example/red", "red")))

    assert from_asset.input_ids == inline.input_ids and from_asset.labels == inline.labels
    assert from_asset.image_parts[0]["image_url"]["url"].startswith("file://")
    asset_batch = collator(tiny, (from_asset,))([{MULTIMODAL_KEY: "train:0"}])
    inline_batch = collator(tiny, (inline,))([{MULTIMODAL_KEY: "train:0"}])
    assert all(torch.equal(asset_batch[name], inline_batch[name]) for name in inline_batch)


def test_an_asset_reference_without_its_dataset_directory_is_refused(tiny: dict[str, Any], tmp_path: Path) -> None:
    from posttrain.common import ContractError

    stray = replace(asset_dataset(tmp_path, "red"), metadata={})
    with pytest.raises(ContractError, match="no asset directory"):
        render(tiny, stray)


def test_over_long_examples_are_dropped_and_reported_when_asked(tiny: dict[str, Any]) -> None:
    from posttrain.train.rendering import render_supervised

    short = SupervisedExample(
        "example/text", ({"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}), (1,)
    )
    data = dataset(image_example("example/red", "red"), short)
    dropped: list[str] = []
    kept = render_supervised(
        tiny["tokenizer"],
        tiny["model"],
        data,
        tiny["renderer"],
        max_length=48,
        processor=tiny["processor"],
        drop_over_max_length=True,
        dropped=dropped,
    )

    assert dropped == ["example/red"]
    assert [sample.id for sample in kept] == ["example/text"]


def test_dropping_every_example_is_refused_and_partial_drops_are_recorded() -> None:
    from posttrain.train.backends.trl.sft import _report_dropped

    events: list[tuple[str, Any]] = []
    metrics: list[Any] = []
    capture = type(
        "Capture",
        (),
        {
            "event": lambda _self, name, attributes: events.append((name, attributes)),
            "metrics": lambda _self, m: metrics.append(m),
        },
    )()
    _report_dropped(capture, ["a"], 2, "train/data")  # pyright: ignore[reportArgumentType]

    assert metrics == [{"train/data/dropped_examples": 1}]
    assert events == [("sft_examples_dropped", {"population": "train/data", "count": 1, "example_ids": ["a"]})]
    with pytest.raises(ValueError, match="every example in train/data exceeds"):
        _report_dropped(capture, ["a", "b"], 2, "train/data")  # pyright: ignore[reportArgumentType]
