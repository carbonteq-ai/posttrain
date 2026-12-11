"""Qualify image-and-text SFT end to end on one GPU with Qwen3.5-0.8B.

Runs the framework's own ``run_sft`` on a generated colour-and-shape dataset whose answers cannot be produced without
the image, then checks what the plan's Milestone 6 requires:

1. training loss falls and ``train/data/images`` counts every training image;
2. the adapter has no vision-tower tensors and reloads strictly through ``load_peft_adapter``;
3. on held-out examples the trained adapter scores the answer much better with the true image than with a blank one;
4. vLLM serves the base model with the adapter (with and without ``language_model_only``) and answers an image prompt.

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
SIZE = 96


def image(colour: str, shape: str, *, blank: bool = False) -> Any:
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (SIZE, SIZE), "white")
    if blank:
        return canvas
    draw = ImageDraw.Draw(canvas)
    box = (16, 16, SIZE - 16, SIZE - 16)
    if shape == "square":
        draw.rectangle(box, fill=colour)
    elif shape == "circle":
        draw.ellipse(box, fill=colour)
    else:
        draw.polygon([(SIZE // 2, 12), (SIZE - 12, SIZE - 12), (12, SIZE - 12)], fill=colour)
    return canvas


def data_url(picture: Any) -> str:
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def answer(colour: str, shape: str) -> str:
    return f"A {colour} {shape}."


def example(index: int, colour: str, shape: str, *, blank: bool = False) -> Any:
    from posttrain.data import SupervisedExample

    return SupervisedExample(
        f"example/{index}",
        (
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url(image(colour, shape, blank=blank))}},
                    {"type": "text", "text": QUESTION},
                ],
            },
            {"role": "assistant", "content": answer(colour, shape)},
        ),
        (1,),
    )


def splits() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    pairs = [(colour, shape) for colour in COLOURS for shape in SHAPES]
    held_out = pairs[::5]  # one pair in five, so every colour and shape still appears in training
    return [pair for pair in pairs if pair not in held_out], held_out


@dataclass
class Capture:
    metrics_seen: list[dict[str, Any]] = field(default_factory=list)

    def event(self, observation: Any) -> None:
        del observation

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
    from posttrain.data import SupervisedDataset
    from posttrain.train import (
        QWEN35_RENDERER,
        LoRAUpdate,
        SFTRequest,
        SFTSettings,
        TrainingBinding,
        TrainingLoop,
        TrainingParallelism,
    )
    from posttrain.train.backends.trl.sft import run_sft

    training_pairs, _ = splits()
    # Two passes over every training pair, so each colour-shape combination is seen with two image renderings.
    examples = [example(index, *pair) for index, pair in enumerate(training_pairs * 2)]
    data = SupervisedDataset("qualification/colour-shapes", "1" * 40, tuple(examples))
    loop = TrainingLoop(max_steps=40, max_length=384, per_device_batch_size=4, learning_rate=5e-4, checkpoint_steps=0)
    target = ExecutionTarget("targets/local-cuda-8gb", "1", "cuda", placement={"world_size": 1})
    binding = TrainingBinding(
        "training/qwen3.5-0.8b-visual-sft",
        "1",
        "trl@qualification",
        QWEN35_RENDERER,
        LoRAUpdate(rank=8, alpha=16),
        target,
        TrainingParallelism(),
    )
    request = SFTRequest(QWEN_35_08B, data, SFTSettings("qwen3.5-0.8b/visual-sft-qualification", loop), binding)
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
    run_sft(context, request, data, None, workspace / "output")
    losses = [entry["train/loss"] for entry in capture.metrics_seen if "train/loss" in entry]
    if not losses:
        losses = [entry["loss"] for entry in capture.metrics_seen if "loss" in entry]
    images = next((entry["train/data/images"] for entry in capture.metrics_seen if "train/data/images" in entry), 0)
    adapter = next(
        path.parent for path in (workspace / "output").rglob("adapter_config.json") if "checkpoint" not in str(path)
    )
    (evidence / "metrics.json").write_text(json.dumps(capture.metrics_seen, default=str, indent=1))
    return {"adapter": str(adapter), "losses": losses, "train_images": images, "train_examples": len(examples)}


def score(adapter: Path) -> dict[str, Any]:
    import inspect
    from dataclasses import replace

    import torch
    from posttrain.common import LocalArtifactRef
    from posttrain.common.variants import QWEN_35_08B
    from posttrain.data import SupervisedDataset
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

    def mean_logp(blank: bool, use_adapter: bool) -> float:
        data = SupervisedDataset(
            "held-out", "2" * 40, tuple(example(index, *pair, blank=blank) for index, pair in enumerate(held_out))
        )
        samples = render_supervised(tokenizer, QWEN_35_08B, data, QWEN35_RENDERER, max_length=384, processor=processor)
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
        return float((chosen * mask).sum() / mask.sum())

    return {
        "adapter_tensors": len(names),
        "vision_tensors": sum(".visual." in name for name in names),
        "held_out_pairs": len(held_out),
        "trained_true_images": mean_logp(blank=False, use_adapter=True),
        "trained_blank_images": mean_logp(blank=True, use_adapter=True),
        "base_true_images": mean_logp(blank=False, use_adapter=False),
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
        prompts = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url(image(colour, shape))}},
                        {"type": "text", "text": QUESTION},
                    ],
                }
            ]
            for colour, shape in held_out
        ]
        if language_model_only:
            # Without the vision tower vLLM can only take text; check the adapter loads and generates.
            prompts = [[{"role": "user", "content": QUESTION}]]
        outputs = llm.chat(
            prompts,
            SamplingParams(temperature=0.0, max_tokens=24),
            lora_request=LoRARequest("qualification", 1, adapter),
            chat_template_kwargs={"enable_thinking": False},
        )
        texts = [output.outputs[0].text.strip() for output in outputs]
        correct = (
            None
            if language_model_only
            else sum(
                colour in text.lower() and shape in text.lower()
                for text, (colour, shape) in zip(texts, held_out, strict=True)
            )
        )
        queue.put({"language_model_only": language_model_only, "texts": texts, "correct": correct})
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
    results["acceptance"] = acceptance = {
        "loss_falls": bool(last < first),
        "images_counted": trained["train_images"] == trained["train_examples"],
        "no_vision_tensors": scores["vision_tensors"] == 0,
        "images_used": scores["trained_true_images"] - scores["trained_blank_images"] >= 1.0,
        "serves_with_images": not results["serving"][0].get("error")
        and (results["serving"][0].get("correct") or 0) >= math.ceil(scores["held_out_pairs"] / 2),
        "serves_language_model_only": not results["serving"][1].get("error"),
    }
    (evidence / "results.json").write_text(json.dumps(results, indent=1))
    print("RESULT " + json.dumps({"acceptance": acceptance, "first_loss": first, "last_loss": last}))


if __name__ == "__main__":
    main()
