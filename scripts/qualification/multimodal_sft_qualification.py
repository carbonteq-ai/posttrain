"""Qualify image-and-text SFT end to end on one GPU with Qwen3.5-0.8B.

Runs the framework's own ``run_sft`` on a generated colour-and-shape dataset whose answers cannot be produced without
the image. Training data is materialized the way a packaged job's is, so its images are content-addressed files beside
``data.jsonl``; validation data is assembled in the job with ``AssetWriter`` and names its own ``asset_root``. Some
examples carry two images, and one carries an image too large for ``max_length``. It then checks:

1. training loss falls, ``train/data/images`` counts every image of every kept example, and
   ``drop_rows_over_max_length`` leaves out exactly the over-long example and names it;
2. validation on held-out examples runs during training, and its loss is finite and falls;
3. the adapter has no vision-tower tensors and reloads strictly through ``load_peft_adapter``;
4. on held-out examples the trained adapter's summed answer log-probability is at least 1 nat higher with the true
   image than with a blank one (a model that reads the image perfectly gains about ln 5 + ln 3 = 2.7 nats), and on
   held-out two-image examples at least 1 nat higher with the images in order than swapped;
5. vLLM serves the base model with the adapter and names colour and shape for most held-out images, clearly more often
   than for blank images, and also loads the adapter with ``language_model_only``.

Usage (inside the online-RL TRL job-kind image, which carries torch, TRL, the renderers fork, torchvision and vLLM):

    PYTHONPATH=<packages/*/src joined by ":"> python multimodal_sft_qualification.py <evidence-dir>

It writes ``results.json`` to the evidence directory and prints one ``RESULT`` line per check.
"""

from __future__ import annotations

import base64
import io
import json
import math
import multiprocessing
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

COLOURS = ("red", "green", "blue", "yellow", "purple")
SHAPES = ("square", "circle", "triangle")
QUESTION = "What colour and shape is drawn in this image? Answer in one short sentence."
PAIR_QUESTION = "What colour and shape is drawn in each image? Answer in order, in one short sentence."
MAX_LENGTH = 384
VALIDATION_STEPS = 20
SIZE = 96
type Item = tuple[str, str, int]  # colour, shape, rendering
RENDERINGS = 4  # distinct images per colour-and-shape pair: position, size and background vary


def image(colour: str, shape: str, variant: int, *, blank: bool = False) -> Any:
    import random

    from PIL import Image, ImageDraw

    rng = random.Random(f"{colour}-{shape}-{variant}")
    shade = rng.randint(225, 255)
    canvas = Image.new("RGB", (SIZE, SIZE), (shade, shade, shade))
    if blank:
        return canvas
    side = rng.randint(36, 64)
    left, top = rng.randint(4, SIZE - side - 4), rng.randint(4, SIZE - side - 4)
    box = (left, top, left + side, top + side)
    draw = ImageDraw.Draw(canvas)
    if shape == "square":
        draw.rectangle(box, fill=colour)
    elif shape == "circle":
        draw.ellipse(box, fill=colour)
    else:
        draw.polygon([(left + side // 2, top), (left + side, top + side), (left, top + side)], fill=colour)
    return canvas


def data_url(picture: Any) -> str:
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def answer(colour: str, shape: str) -> str:
    return f"A {colour} {shape}."


def messages(pictures: list[Any], question: str, reply: str) -> list[dict[str, Any]]:
    images = [{"type": "image_url", "image_url": {"url": data_url(picture)}} for picture in pictures]
    return [
        {"role": "user", "content": [*images, {"type": "text", "text": question}]},
        {"role": "assistant", "content": reply},
    ]


def single(item: Item, *, blank: bool = False) -> list[dict[str, Any]]:
    colour, shape, variant = item
    return messages([image(colour, shape, variant, blank=blank)], QUESTION, answer(colour, shape))


def pair(first: Item, second: Item, *, swapped: bool = False) -> list[dict[str, Any]]:
    """Two images and an answer naming them in order; ``swapped`` shows the images in the wrong order."""

    pictures = [image(*first), image(*second)]
    reply = f"First a {first[0]} {first[1]}, then a {second[0]} {second[1]}."
    return messages(pictures[::-1] if swapped else pictures, PAIR_QUESTION, reply)


def pairs(items: list[Item], count: int) -> list[tuple[Item, Item]]:
    """``count`` distinct ordered pairs of differently coloured and shaped items."""

    import random

    choices = [(a, b) for a in items for b in items if a[0] != b[0] and a[1] != b[1]]
    return random.Random(7).sample(choices, count)


def in_job_dataset(name: str, conversations: list[list[dict[str, Any]]], assets: Path) -> Any:
    """A dataset assembled inside the job: its images live in ``assets``, which its metadata names."""

    from posttrain.data import ASSET_ROOT_METADATA, AssetWriter, SupervisedDataset, SupervisedExample

    writer = AssetWriter(assets)
    examples = tuple(
        SupervisedExample(f"{name}/{index}", tuple(writer.externalize(conversation)), (1,))
        for index, conversation in enumerate(conversations)
    )
    return SupervisedDataset(f"qualification/{name}", "1" * 40, examples, {ASSET_ROOT_METADATA: str(assets)})


def packaged_dataset(conversations: list[list[dict[str, Any]]], root: Path) -> Any:
    """Materialize and load a dataset as a packaged job does, with its images in ``assets/`` beside ``data.jsonl``."""

    from posttrain.data import DatasetLoadPlan, load_materialized_dataset, materialize_dataset

    root.mkdir(parents=True, exist_ok=True)
    rows = "".join(json.dumps({"messages": conversation}) + "\n" for conversation in conversations)
    (root / "train.jsonl").write_text(rows, encoding="utf-8")
    plan = DatasetLoadPlan(
        id="datasets/colour-shapes@1",
        revision="1",
        kind="supervised",
        source={"kind": "jsonl", "path": "train.jsonl"},
        format="messages",
    )
    return load_materialized_dataset(plan, materialize_dataset(plan, state_dir=root / "state", project_root=root))


def datasets(root: Path) -> tuple[Any, Any]:
    """(training, validation); the last training example's image is too large for ``MAX_LENGTH``."""

    from PIL import Image

    training, held_out = splits()
    oversized = messages([Image.new("RGB", (1024, 1024), "red")], QUESTION, answer("red", "square"))
    train_data = packaged_dataset(
        [*(single(item) for item in training), *(pair(*items) for items in pairs(training, 24)), oversized],
        root / "packaged",
    )
    validation_data = in_job_dataset(
        "validation",
        [*(single(item) for item in held_out), *(pair(*items) for items in pairs(held_out, 8))],
        root / "validation-assets",
    )
    return train_data, validation_data


def splits() -> tuple[list[Item], list[Item]]:
    """(colour, shape, rendering) triples; held-out pairs never appear in training, in any rendering."""

    kinds = [(colour, shape) for colour in COLOURS for shape in SHAPES]
    held_out = kinds[::5]  # one pair in five, so every colour and shape still appears in training
    expand = lambda chosen: [(colour, shape, variant) for colour, shape in chosen for variant in range(RENDERINGS)]  # noqa: E731
    return expand([kind for kind in kinds if kind not in held_out]), expand(held_out)


@dataclass
class Capture:
    metrics_seen: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)

    def event(self, observation: Any) -> None:
        self.events.append({"name": observation.name, **dict(observation.attributes)})

    def metric(self, observation: Any) -> None:
        self.metrics_seen.append({observation.name: observation.value, "step": observation.step})

    def metrics(self, observation: Any) -> None:
        self.metrics_seen.append({**dict(observation.values), "step": observation.step})

    def trace(self, observation: Any) -> None:
        del observation

    def trace_fact_update(self, observation: Any) -> None:
        del observation

    def artifact(self, artifact: Any) -> None:
        del artifact


def train(evidence: Path) -> dict[str, Any]:
    from posttrain.common import ExecutionTarget, RunContext
    from posttrain.common.variants import QWEN_35_08B
    from posttrain.train import (
        QWEN35_RENDERER,
        LoRAUpdate,
        SFTRequest,
        SFTSettings,
        SFTValidationSettings,
        TrainingBinding,
        TrainingLoop,
        TrainingParallelism,
    )
    from posttrain.train.backends.trl.sft import run_sft

    data, validation_data = datasets(evidence / "data")
    loop = TrainingLoop(
        max_steps=60, max_length=MAX_LENGTH, per_device_batch_size=4, learning_rate=5e-4, checkpoint_steps=0
    )
    target = ExecutionTarget("targets/local-cuda-8gb", "1", "cuda", placement={"world_size": 1})
    binding = TrainingBinding(
        "training/qwen3.5-0.8b-visual-sft",
        "1",
        "trl@qualification",
        QWEN35_RENDERER,
        LoRAUpdate(rank=8, alpha=16),
        target,
        TrainingParallelism(),
        backend_options={"drop_rows_over_max_length": True},
    )
    settings = SFTSettings(
        "qwen3.5-0.8b/visual-sft-qualification",
        loop,
        validation=SFTValidationSettings(steps=VALIDATION_STEPS, per_device_batch_size=4, on_start=True),
    )
    request = SFTRequest(QWEN_35_08B, data, settings, binding, validation_data=validation_data)
    capture = Capture()
    workspace = evidence / "run"
    workspace.mkdir(parents=True, exist_ok=True)
    context = RunContext(
        project_id="projects/qualification",
        work_package_id="work-packages/multimodal-sft",
        run_id="runs/multimodal-sft",
        job_kind="train.sft",
        job_definition_version="1",
        workspace=workspace,
        observer=capture,  # pyright: ignore[reportArgumentType]
    )
    run_sft(context, request, data, validation_data, workspace / "output")
    losses = [entry["train/loss"] for entry in capture.metrics_seen if "train/loss" in entry]
    if not losses:
        losses = [entry["loss"] for entry in capture.metrics_seen if "loss" in entry]

    def recorded(name: str) -> list[Any]:
        return [entry[name] for entry in capture.metrics_seen if name in entry]

    kept = data.examples[:-1]
    adapter = workspace / "adapter"  # run_sft exports beside its output directory
    (evidence / "metrics.json").write_text(json.dumps(capture.metrics_seen, default=str, indent=1))
    return {
        "adapter": str(adapter),
        "losses": losses,
        "validation_losses": recorded("train/validation/loss"),
        "train_images": recorded("train/data/images"),
        "kept_images": sum(example.image_count for example in kept),
        "kept_examples": len(kept),
        "validation_images": recorded("train/validation/data/images"),
        "dropped_examples": recorded("train/data/dropped_examples"),
        "dropped_ids": [
            list(event["example_ids"]) for event in capture.events if event["name"] == "sft_examples_dropped"
        ],
        "over_long_id": data.examples[-1].id,
    }


def score(adapter: Path) -> dict[str, Any]:
    import inspect
    from dataclasses import replace

    import torch
    from posttrain.common import LocalArtifactRef
    from posttrain.common.variants import QWEN_35_08B
    from posttrain.train import QWEN35_RENDERER
    from posttrain.train.backends.trl.common import load_peft_adapter
    from posttrain.train.backends.trl.multimodal import MULTIMODAL_KEY, MultimodalSFTCollator
    from posttrain.train.rendering import render_supervised
    from safetensors import safe_open
    from transformers import AutoModelForMultimodalLM, AutoProcessor, AutoTokenizer

    with safe_open(str(adapter / "adapter_model.safetensors"), "pt") as tensors:
        names = list(tensors.keys())
    pin = {"revision": QWEN_35_08B.base.revision}
    tokenizer = AutoTokenizer.from_pretrained(QWEN_35_08B.base.repo_id, **pin)
    processor = AutoProcessor.from_pretrained(QWEN_35_08B.base.repo_id, **pin)
    base = AutoModelForMultimodalLM.from_pretrained(QWEN_35_08B.base.repo_id, dtype=torch.bfloat16, **pin).cuda()
    variant = replace(QWEN_35_08B, artifact=LocalArtifactRef(adapter, "a" * 64), form="adapter")
    model = load_peft_adapter(base, variant, {"PeftModel": __import__("peft").PeftModel}, trainable=False).eval()
    _, held_out = splits()

    def answer_logp(name: str, conversations: list[list[dict[str, Any]]], use_adapter: bool = True) -> float:
        """Mean over held-out examples of the summed log-probability of the supervised answer tokens.

        A sum per example, not a mean per token: the answer's scaffold tokens score the same with or without the
        image, so only the colour and shape tokens move it.
        """

        data = in_job_dataset(name, conversations, adapter.parent / "scoring-assets")
        samples = render_supervised(
            tokenizer, QWEN_35_08B, data, QWEN35_RENDERER, max_length=MAX_LENGTH, processor=processor
        )
        rendered = {str(index): sample for index, sample in enumerate(samples)}
        collator = MultimodalSFTCollator(
            rendered,
            processor.image_processor,
            tokenizer.pad_token_id,
            inspect.signature(model.get_base_model().forward).parameters,
        )
        batch = {name: value.cuda() for name, value in collator([{MULTIMODAL_KEY: key} for key in rendered]).items()}
        labels = batch.pop("labels")
        with torch.no_grad():
            if use_adapter:
                logits = model(**batch).logits
            else:
                with model.disable_adapter():
                    logits = model(**batch).logits
        logps = torch.log_softmax(logits[:, :-1].float(), dim=-1)
        targets = labels[:, 1:]
        mask = targets != -100
        chosen = logps.gather(-1, targets.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        return float((chosen * mask).sum(dim=1).mean())

    true_images = [single(item) for item in held_out]
    held_out_pairs = pairs(held_out, 8)
    return {
        "adapter_tensors": len(names),
        "vision_tensors": sum(".visual." in name for name in names),
        "held_out_examples": len(held_out),
        "trained_true_images": answer_logp("true", true_images),
        "trained_blank_images": answer_logp("blank", [single(item, blank=True) for item in held_out]),
        "base_true_images": answer_logp("base", true_images, use_adapter=False),
        "held_out_pairs": len(held_out_pairs),
        "trained_pairs_in_order": answer_logp("in-order", [pair(*items) for items in held_out_pairs]),
        "trained_pairs_swapped": answer_logp("swapped", [pair(*items, swapped=True) for items in held_out_pairs]),
    }


def serve(adapter: str, language_model_only: bool, queue: Any) -> None:
    try:
        from posttrain.common.variants import QWEN_35_08B
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        _, held_out = splits()
        llm = LLM(
            model=QWEN_35_08B.base.repo_id,
            revision=QWEN_35_08B.base.revision,
            dtype="bfloat16",
            enable_lora=True,
            max_lora_rank=8,
            max_loras=1,
            gpu_memory_utilization=0.6,
            max_model_len=1024,
            enforce_eager=True,
            language_model_only=language_model_only,
            limit_mm_per_prompt=None if language_model_only else {"image": 1},
        )

        def ask(blank: bool) -> list[str]:
            prompts = [
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": data_url(image(colour, shape, variant, blank=blank))},
                            },
                            {"type": "text", "text": QUESTION},
                        ],
                    }
                ]
                for colour, shape, variant in held_out
            ]
            if language_model_only:
                # Without the vision tower vLLM takes text only; check the adapter loads and generates.
                prompts = [[{"role": "user", "content": QUESTION}]]
            outputs = llm.chat(
                prompts,
                SamplingParams(temperature=0.0, max_tokens=24),
                lora_request=LoRARequest("qualification", 1, adapter),
                chat_template_kwargs={"enable_thinking": False},
            )
            return [output.outputs[0].text.strip() for output in outputs]

        def correct(texts: list[str]) -> int:
            return sum(
                colour in text.lower() and shape in text.lower()
                for text, (colour, shape, _) in zip(texts, held_out, strict=True)
            )

        if language_model_only:
            queue.put({"language_model_only": True, "texts": ask(blank=False)})
            return
        true_texts, blank_texts = ask(blank=False), ask(blank=True)
        queue.put(
            {
                "language_model_only": False,
                "texts": true_texts,
                "correct": correct(true_texts),
                "blank_texts": blank_texts,
                "correct_blank": correct(blank_texts),
            }
        )
    except Exception as error:  # noqa: BLE001 - reported as evidence
        queue.put({"language_model_only": language_model_only, "error": f"{type(error).__name__}: {error}"[:1500]})


def serve_isolated(adapter: str, language_model_only: bool) -> dict[str, Any]:
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=serve, args=(adapter, language_model_only, queue))
    process.start()
    process.join()
    return queue.get() if not queue.empty() else {"language_model_only": language_model_only, "error": "no result"}


def main() -> None:
    evidence = Path(sys.argv[1])
    evidence.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    results["training"] = trained = train(evidence)
    print("RESULT " + json.dumps({"training": {**trained, "losses": trained["losses"][:3] + trained["losses"][-3:]}}))
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()
    results["scores"] = scores = score(Path(trained["adapter"]))
    print("RESULT " + json.dumps({"scores": scores}))
    gc.collect()
    torch.cuda.empty_cache()
    results["serving"] = [serve_isolated(trained["adapter"], only) for only in (False, True)]
    print("RESULT " + json.dumps({"serving": results["serving"]}))
    losses = trained["losses"]
    first, last = sum(losses[:5]) / 5, sum(losses[-5:]) / 5
    validation = trained["validation_losses"]
    results["acceptance"] = acceptance = {
        "loss_falls": bool(last < first),
        "images_counted": trained["train_images"] == [trained["kept_images"]],
        "over_long_example_dropped": trained["dropped_examples"] == [1]
        and trained["dropped_ids"] == [[trained["over_long_id"]]],
        "validation_loss_falls": len(validation) >= 2
        and all(math.isfinite(loss) for loss in validation)
        and validation[-1] < validation[0],
        "no_vision_tensors": scores["vision_tensors"] == 0,
        "images_used": scores["trained_true_images"] - scores["trained_blank_images"] >= 1.0,
        "image_order_used": scores["trained_pairs_in_order"] - scores["trained_pairs_swapped"] >= 1.0,
        "serves_with_images": not results["serving"][0].get("error")
        and (results["serving"][0].get("correct") or 0) >= math.ceil(scores["held_out_examples"] / 2)
        and (results["serving"][0].get("correct") or 0) > (results["serving"][0].get("correct_blank") or 0),
        "serves_language_model_only": not results["serving"][1].get("error"),
    }
    (evidence / "results.json").write_text(json.dumps(results, indent=1))
    print("RESULT " + json.dumps({"acceptance": acceptance, "first_loss": first, "last_loss": last}))


if __name__ == "__main__":
    main()
