"""Shared TRL adapter mechanics with lazy framework imports."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from posttrain.common import JsonValue, LocalArtifactRef, ModelVariant, ProducedArtifact, RunContext

from ...adaptive_curriculum import CURRICULUM_SNAPSHOT_NAME
from ...bindings import (
    FullParameterUpdate,
    LoRAUpdate,
    ParameterUpdatePlan,
    QLoRAUpdate,
    QuantizationAwareUpdate,
    _peft_target_modules,
)
from ...precision import TrainingPrecision, rollout_dtype
from ...profiles import TrainingLoop
from ...results import TrainingSummary
from ..common import BackendTrainingResult
from ..retention import validate_adapter_only_directory

_COMMIT_SHA = re.compile(r"^[0-9a-f]{40}$")


def framework_imports() -> dict[str, Any]:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForMultimodalLM,
            AutoProcessor,
            AutoTokenizer,
            BitsAndBytesConfig,
            TrainerCallback,
            set_seed,
        )
        from transformers.trainer_utils import get_last_checkpoint
    except ImportError as error:
        raise RuntimeError("install posttrain-train with the trl extra") from error
    return {
        "torch": torch,
        "Dataset": Dataset,
        "LoraConfig": LoraConfig,
        "PeftModel": PeftModel,
        "get_peft_model": get_peft_model,
        "prepare_model_for_kbit_training": prepare_model_for_kbit_training,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoModelForMultimodalLM": AutoModelForMultimodalLM,
        "AutoProcessor": AutoProcessor,
        "AutoTokenizer": AutoTokenizer,
        "BitsAndBytesConfig": BitsAndBytesConfig,
        "TrainerCallback": TrainerCallback,
        "set_seed": set_seed,
        "get_last_checkpoint": get_last_checkpoint,
    }


def vllm_rollout_options(
    model: ModelVariant, engine: Mapping[str, JsonValue]
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Validate and translate shared rollout-engine selections for colocated TRL."""
    speculative = engine.get("speculative_config")
    if speculative is not None:
        if engine.get("mode", "colocate") != "colocate":
            raise ValueError("TRL trainer-side speculative_config requires colocated vLLM mode")
        if not isinstance(speculative, Mapping):
            raise ValueError("TRL rollout speculative_config must be a mapping")
        method = speculative.get("method")
        if method == "uno":
            raise ValueError("Uno speculative rollout was removed with the vLLM v0.35 fork (Posttrain 0.5.0)")
        if method not in {"mtp", "dspark", "dflash"}:
            raise ValueError("TRL supports only native MTP, DSpark or DFlash speculative rollout")
        count = speculative.get("num_speculative_tokens")
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError("TRL speculative num_speculative_tokens must be a positive integer")
        if method == "mtp":
            if not model.capabilities.mtp:
                raise ValueError(f"model variant {model.id!r} does not declare MTP capability")
            speculative = _resolve_speculative_assistant(model, speculative)
        else:
            _require_pinned_drafter(speculative, "DSpark" if method == "dspark" else "DFlash")

    values: dict[str, Any] = {}
    if engine.get("mode", "colocate") == "colocate":
        # TRL passes model.name_or_path to vLLM without the Transformers
        # revision. Preserve the base pin even when training a local adapter
        # so the worker never needs a cached refs/main for the base model.
        values["revision"] = model.base.revision
    if engine.get("text_only"):
        values["language_model_only"] = True
    if engine.get("skip_mm_profiling"):
        values["skip_mm_profiling"] = True
    for key in ("max_num_seqs", "max_num_batched_tokens", "kv_cache_memory_bytes"):
        requested = engine.get(key)
        if requested is not None:
            if isinstance(requested, bool) or not isinstance(requested, int) or requested < 1:
                raise ValueError(f"TRL rollout {key} must be a positive integer")
            values[key] = requested
    if engine.get("enforce_eager") is not None:
        enforce_eager = engine["enforce_eager"]
        if not isinstance(enforce_eager, bool):
            raise ValueError("TRL rollout enforce_eager must be a boolean")
        values["enforce_eager"] = enforce_eager
    disable_torch_compile = engine.get("disable_torch_compile")
    if disable_torch_compile is not None:
        if not isinstance(disable_torch_compile, bool):
            raise ValueError("TRL rollout disable_torch_compile must be a boolean")
        # This is consumed by the job entrypoint before importing torch.  It
        # is intentionally not passed as a vLLM constructor kwarg: the
        # switch also disables compile-decorated MTP helper modules.
    for key in ("enable_chunked_prefill", "enable_prefix_caching"):
        requested = engine.get(key)
        if requested is not None:
            if not isinstance(requested, bool):
                raise ValueError(f"TRL rollout {key} must be a boolean")
            values[key] = requested
    flash_attn_version = engine.get("flash_attn_version")
    attention_config: dict[str, Any] = {}
    if flash_attn_version is not None:
        if (
            isinstance(flash_attn_version, bool)
            or not isinstance(flash_attn_version, int)
            or flash_attn_version not in {2, 3, 4}
        ):
            raise ValueError("TRL rollout flash_attn_version must be one of 2, 3, or 4")
        attention_config["flash_attn_version"] = flash_attn_version
    attention_backend_priority = engine.get("attention_backend_priority")
    if attention_backend_priority is not None:
        if not isinstance(attention_backend_priority, (list, tuple)):
            raise ValueError("TRL rollout attention_backend_priority must be a list or tuple")
        if not attention_backend_priority:
            raise ValueError("TRL rollout attention_backend_priority must not be empty")
        if any(
            not isinstance(backend, str) or not backend or backend != backend.upper()
            for backend in attention_backend_priority
        ):
            raise ValueError("TRL rollout attention_backend_priority entries must be non-empty uppercase backend names")
        if len(set(attention_backend_priority)) != len(attention_backend_priority):
            raise ValueError("TRL rollout attention_backend_priority must not contain duplicates")
        # vLLM's public AttentionConfig accepts one selected backend.  Keep
        # priority ordering in the framework policy, but compile its first
        # eligible choice to the scalar runtime contract.
        attention_config["backend"] = attention_backend_priority[0]
    if attention_config:
        values["attention_config"] = attention_config
    kv_cache_dtype = engine.get("kv_cache_dtype")
    if kv_cache_dtype is not None:
        if not isinstance(kv_cache_dtype, str) or not kv_cache_dtype:
            raise ValueError("TRL rollout kv_cache_dtype must be a non-empty string")
        values["kv_cache_dtype"] = kv_cache_dtype
    # vLLM follows the checkpoint dtype unless the binding selects one; a
    # TurboQuant KV cache implies (and only accepts) float16.
    dtype, _source = rollout_dtype(engine)
    if dtype is not None:
        values["dtype"] = dtype
    if speculative is not None:
        values["disable_log_stats"] = False
    return dict(speculative) if isinstance(speculative, Mapping) else None, values or None


def _require_pinned_drafter(speculative: Mapping[str, JsonValue], name: str) -> None:
    """Require a DSpark or DFlash drafter named by repository and immutable commit.

    The target verifies every drafted token, so the drafter changes speed but
    never the sampled tokens; pinning it keeps that speed reproducible.
    """
    drafter = speculative.get("model")
    revision = speculative.get("revision")
    if not isinstance(drafter, str) or drafter.count("/") != 1:
        raise ValueError(f"TRL {name} speculative rollout requires model as an owner/repository string")
    if not isinstance(revision, str) or _COMMIT_SHA.fullmatch(revision) is None:
        raise ValueError(f"TRL {name} speculative revision must be a full 40-character commit SHA")


def _resolve_speculative_assistant(
    model: ModelVariant, speculative: Mapping[str, JsonValue]
) -> Mapping[str, JsonValue | str]:
    """Materialize a pinned paired assistant into the worker HF cache.

    vLLM's Gemma MTP config accepts a local/repository ``model`` path but does
    not accept a revision field. The framework keeps the immutable revision in
    the binding and resolves it before constructing the colocated TRL engine.
    Native MTP mappings remain unchanged.
    """

    assistant_model = speculative.get("assistant_model")
    assistant_revision = speculative.get("assistant_revision")
    if model.family == "gemma4" and assistant_model is None and assistant_revision is None:
        raise ValueError("Gemma MTP requires assistant_model and assistant_revision")
    if assistant_model is None and assistant_revision is None:
        return speculative
    if not isinstance(assistant_model, str) or not assistant_model.strip() or assistant_model.count("/") != 1:
        raise ValueError("TRL MTP assistant_model must be an owner/repository string")
    if not isinstance(assistant_revision, str) or _COMMIT_SHA.fullmatch(assistant_revision) is None:
        raise ValueError("TRL MTP assistant_revision must be a full 40-character commit SHA")

    expected_repo = model.provenance.get("mtp_assistant_repo_id")
    expected_revision = model.provenance.get("mtp_assistant_revision")
    if isinstance(expected_repo, str) and assistant_model != expected_repo:
        raise ValueError(
            f"MTP assistant_model {assistant_model!r} does not match model variant {model.id!r} provenance"
        )
    if isinstance(expected_revision, str) and assistant_revision != expected_revision:
        raise ValueError(f"MTP assistant_revision does not match model variant {model.id!r} provenance")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError("install posttrain-train with the trl extra for paired-assistant MTP") from error
    local_path = snapshot_download(repo_id=assistant_model, revision=assistant_revision)
    resolved = dict(speculative)
    resolved.pop("assistant_model", None)
    resolved.pop("assistant_revision", None)
    resolved["model"] = str(local_path)
    return resolved


def load_tokenizer(model: ModelVariant, imports: dict[str, Any]) -> Any:
    trust_remote_code = model.provenance.get("trust_remote_code") is True
    tokenizer = imports["AutoTokenizer"].from_pretrained(
        model.base.repo_id,
        revision=model.base.revision,
        trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_processor(model: ModelVariant, imports: dict[str, Any]) -> Any:
    """Load the model's image processor at the variant's pinned revision."""

    try:
        return imports["AutoProcessor"].from_pretrained(
            model.base.repo_id,
            revision=model.base.revision,
            trust_remote_code=model.provenance.get("trust_remote_code") is True,
        )
    except ImportError as error:
        raise RuntimeError(
            f"training on images needs the image processor of {model.base.repo_id}, and this environment lacks a "
            "package it imports (Qwen3.5 and Gemma 4 need torchvision); use a job image that carries it"
        ) from error


def load_trainable_model(
    model: ModelVariant,
    update: ParameterUpdatePlan,
    loop: TrainingLoop,
    imports: dict[str, Any],
    *,
    model_dtype: str = "bfloat16",
    multimodal: bool = False,
) -> Any:
    """Load the trainable base and wrap it in the update plan's adapter.

    ``multimodal`` loads the class that carries the vision tower and keeps the adapter on the language model.
    """
    torch = imports["torch"]
    if isinstance(update, QuantizationAwareUpdate):
        raise ValueError("the TRL adapter does not yet implement quantization-aware updates")
    if model_dtype not in {"bfloat16", "float16", "float32"}:
        raise ValueError("TRL trainable model dtype must be 'bfloat16', 'float16' or 'float32'")
    dtype = getattr(torch, model_dtype)
    if isinstance(update, QLoRAUpdate) and model_dtype != "bfloat16":
        raise ValueError("QLoRA training requires bfloat16 compute dtype")
    if model_dtype == "float16" and not isinstance(update, LoRAUpdate):
        # Loss scaling steps float32 master weights; only PEFT LoRA adapters are
        # float32 over a float16 base.
        raise ValueError("float16 training requires a LoRA update")
    quantization_config = (
        imports["BitsAndBytesConfig"](
            load_in_4bit=True,
            bnb_4bit_quant_type=update.quant_type,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=update.double_quant,
        )
        if isinstance(update, QLoRAUpdate)
        else None
    )
    base = load_pretrained_base(
        model, imports, dtype=dtype, quantization_config=quantization_config, multimodal=multimodal
    )
    base.config.use_cache = False
    if isinstance(update, QLoRAUpdate):
        base = imports["prepare_model_for_kbit_training"](
            base,
            use_gradient_checkpointing=loop.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    if model.form == "foundation":
        if update.kind == "full":
            return base
        assert isinstance(update, (LoRAUpdate, QLoRAUpdate))
        lora_options: dict[str, Any] = {}
        if multimodal:
            from .multimodal import language_model_exclusion

            lora_options["exclude_modules"] = language_model_exclusion(base)
        config = imports["LoraConfig"](
            r=update.rank,
            lora_alpha=update.alpha,
            lora_dropout=update.dropout,
            target_modules=_peft_target_modules(update.target_modules),
            bias="none",
            task_type="CAUSAL_LM",
            **lora_options,
        )
        return imports["get_peft_model"](base, config)
    if model.form not in {"adapter", "peft-adapter"}:
        raise ValueError("training currently accepts foundation or PEFT-adapter variants")
    if update.kind == "full":
        raise ValueError("full-parameter updates cannot resume from a PEFT-adapter variant")
    return load_peft_adapter(base, model, imports, trainable=True)


def load_pretrained_base(
    model: ModelVariant,
    imports: dict[str, Any],
    *,
    dtype: Any,
    quantization_config: Any = None,
    multimodal: bool = False,
) -> Any:
    """Load a variant's pinned base model on the first GPU."""
    load_options: dict[str, Any] = {
        "revision": model.base.revision,
        "device_map": {"": 0},
        "dtype": dtype,
        "attn_implementation": "sdpa",
        "trust_remote_code": model.provenance.get("trust_remote_code") is True,
    }
    if quantization_config is not None:
        load_options["quantization_config"] = quantization_config
    # Transformers picks each family's causal-LM class (Gemma 4: its multimodal class; Qwen3.5: text-only). Image
    # training needs the vision tower whatever the family, so it loads the multimodal class.
    factory = imports["AutoModelForMultimodalLM"] if multimodal else imports["AutoModelForCausalLM"]
    return factory.from_pretrained(model.base.repo_id, **load_options)


# Vision-language checkpoints (for example Qwen3.5 loaded as ...ForConditionalGeneration) name their
# text layers "model.language_model.layers.*"; the text-only causal-LM class names them "model.layers.*".
_LANGUAGE_MODEL_SEGMENT = ".language_model."


def load_peft_adapter(base: Any, model: ModelVariant, imports: dict[str, Any], *, trainable: bool) -> Any:
    """Apply a variant's materialized PEFT adapter to its loaded base, refusing a partial load.

    PEFT only warns when adapter weights match no module and leaves those LoRA weights freshly
    initialised, which silently trains or scores a different model. Adapter keys that differ from
    the loaded base only by the vision-language ``language_model`` segment are translated; any
    adapter weight that still does not land raises.
    """
    if not isinstance(model.artifact, LocalArtifactRef):
        raise ValueError("the host must materialize a remote adapter artifact before training")
    if not model.artifact.path.is_dir():
        raise FileNotFoundError(model.artifact.path)
    path = model.artifact.path
    checkable = hasattr(base, "named_modules") and any(
        (path / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")
    )
    source = _adapter_matching_base(base, path) if checkable else path
    loaded = imports["PeftModel"].from_pretrained(base, source, is_trainable=trainable)
    if checkable and hasattr(loaded, "state_dict"):
        _require_complete_adapter(loaded, source)
    return loaded


def _adapter_weights_file(path: Path) -> Path:
    for name in ("adapter_model.safetensors", "adapter_model.bin"):
        if (path / name).is_file():
            return path / name
    raise FileNotFoundError(f"no adapter weights in {path}")


def _read_adapter(path: Path) -> dict[str, Any]:
    weights = _adapter_weights_file(path)
    if weights.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(weights))
    import torch

    return torch.load(str(weights), map_location="cpu", weights_only=True)


def _adapter_matching_base(base: Any, path: Path) -> Path:
    """The adapter directory to load: the original, or a copy with keys translated to the base's naming."""

    names = {name for name, _ in base.named_modules()}
    has_segment = any(_LANGUAGE_MODEL_SEGMENT.strip(".") in name.split(".") for name in names)
    tensors = _read_adapter(path)
    keys = list(tensors)
    adapter_has_segment = any(_LANGUAGE_MODEL_SEGMENT in key for key in keys)
    if adapter_has_segment == has_segment or not keys:
        return path
    if adapter_has_segment:
        renamed = {key.replace(_LANGUAGE_MODEL_SEGMENT, ".", 1): value for key, value in tensors.items()}
    else:
        renamed = {
            key.replace(".model.layers.", ".model.language_model.layers.", 1): value for key, value in tensors.items()
        }
    import shutil
    import tempfile

    from safetensors.torch import save_file

    target = Path(tempfile.mkdtemp(prefix="posttrain-adapter-"))
    for item in path.iterdir():
        if item.is_file() and not item.name.startswith("adapter_model."):
            shutil.copy2(item, target / item.name)
    save_file({key: value.contiguous() for key, value in renamed.items()}, str(target / "adapter_model.safetensors"))
    return target


def _require_complete_adapter(model: Any, path: Path) -> None:
    """Every weight in the adapter file must equal a loaded LoRA parameter of the model."""

    import torch

    expected = _read_adapter(path)
    state = {name.replace(".default.", "."): value for name, value in model.state_dict().items()}
    missing = [key for key in expected if key not in state]
    if missing:
        raise ValueError(
            f"{len(missing)} of {len(expected)} adapter weights match no module of the loaded base "
            f"(first: {missing[0]}); the adapter was trained on a differently named model"
        )
    differing = [
        key
        for key, value in expected.items()
        if not torch.allclose(
            state[key].detach().to("cpu", torch.float32), value.to("cpu", torch.float32), rtol=1e-2, atol=1e-4
        )
    ]
    if differing:
        raise ValueError(f"{len(differing)} adapter weights did not load (first: {differing[0]})")


def emit_parameter_counts(context: RunContext, model: Any, update: ParameterUpdatePlan) -> None:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if trainable < 1:
        raise RuntimeError(f"training selected no parameters: trainable={trainable}, total={total}")
    if not isinstance(update, FullParameterUpdate) and trainable >= total:
        raise RuntimeError(f"invalid PEFT parameter selection: trainable={trainable}, total={total}")
    context.metrics(
        {
            "train/parameters_total": total,
            "train/parameters_trainable": trainable,
            "train/parameters_trainable_fraction": trainable / total,
        }
    )


def emit_runtime_versions(context: RunContext, imports: dict[str, Any]) -> None:
    torch = imports["torch"]
    try:
        bitsandbytes_version = version("bitsandbytes")
    except PackageNotFoundError:
        bitsandbytes_version = None
    context.event(
        "training_runtime_resolved",
        {
            "python": sys.version.split()[0],
            "torch": version("torch"),
            "transformers": version("transformers"),
            "trl": version("trl"),
            "peft": version("peft"),
            "bitsandbytes": bitsandbytes_version,
            "datasets": version("datasets"),
            "cuda": str(torch.version.cuda),
        },
    )


type MetricNormalizer = Callable[[int, Mapping[str, object]], Mapping[str, float]]


def callback_type(
    context: RunContext,
    imports: dict[str, Any],
    *,
    metric_normalizer: MetricNormalizer | None = None,
) -> type[Any]:
    parent = imports["TrainerCallback"]

    class ObservationCallback(parent):
        def __init__(self) -> None:
            super().__init__()
            self._step_started_at: float | None = None
            self._last_token_count: float | None = None
            self._last_token_time: float | None = None

        def on_step_begin(self, args: Any, state: Any, control: Any, **_: Any) -> Any:
            del args, state
            self._step_started_at = time.perf_counter()
            return control

        def on_step_end(self, args: Any, state: Any, control: Any, **_: Any) -> Any:
            del args
            if self._step_started_at is not None:
                context.metric(
                    "train/step_time_seconds",
                    time.perf_counter() - self._step_started_at,
                    step=int(state.global_step),
                )
                self._step_started_at = None
            return control

        def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **_: Any) -> Any:
            values: dict[str, float] = {}
            non_finite: tuple[str, float] | None = None
            records = logs or {}
            if metric_normalizer is not None:
                values.update(metric_normalizer(int(state.global_step), records))
            else:
                for name, value in records.items():
                    if isinstance(value, int | float):
                        numeric = float(value)
                        if not math.isfinite(numeric):
                            # Preserve all valid values from this report before
                            # failing.  A native trainer commonly reports loss
                            # and grad_norm together; dropping the loss makes a
                            # non-finite gradient impossible to diagnose from
                            # retained run evidence.
                            non_finite = (name, numeric)
                            continue
                        metric_name = (
                            f"train/validation/{name.removeprefix('eval_')}"
                            if name.startswith("eval_")
                            else f"train/{name}"
                        )
                        values[metric_name] = numeric
            grad_norm = (logs or {}).get("grad_norm")
            max_grad_norm = getattr(args, "max_grad_norm", None)
            if (
                isinstance(grad_norm, int | float)
                and math.isfinite(float(grad_norm))
                and isinstance(max_grad_norm, int | float)
            ):
                values["train/gradient_clipped"] = float(grad_norm >= max_grad_norm)
            token_count = (logs or {}).get("num_tokens")
            now = time.perf_counter()
            if isinstance(token_count, int | float):
                numeric_tokens = float(token_count)
                if self._last_token_count is not None and self._last_token_time is not None:
                    elapsed = now - self._last_token_time
                    delta = numeric_tokens - self._last_token_count
                    if elapsed > 0 and delta >= 0:
                        values["train/non_padding_tokens_per_second"] = delta / elapsed
                self._last_token_count = numeric_tokens
                self._last_token_time = now
            if values:
                context.metrics(values, step=int(state.global_step))
            if non_finite is not None:
                name, numeric = non_finite
                context.event(
                    "training_non_finite_metric",
                    {
                        "metric": name,
                        "value_class": "nan" if math.isnan(numeric) else "infinite",
                        "global_step": int(state.global_step),
                    },
                )
                raise FloatingPointError(f"non-finite training metric {name}={numeric}")
            return control

    return ObservationCallback


Technique = Literal["sft", "dpo", "grpo", "dapo", "olmo3", "sampo", "gdpo", "capo", "distill"]


class CheckpointPublisher:
    """Publish one complete TRL checkpoint directory as the run's checkpoint views.

    A periodic save and a cancellation save share this path, so both produce the
    same controller snapshot, reward-contract record, recovery view, and model view.
    """

    def __init__(
        self,
        context: RunContext,
        *,
        model: ModelVariant,
        technique: Technique,
        settings: Any,
        update: ParameterUpdatePlan,
        workspace: Path,
        reward_contract: str | None = None,
        checkpoint_state_writer: Callable[[Path], None] | None = None,
    ) -> None:
        self.context = context
        self.model = model
        self.technique: Technique = technique
        self.settings = settings
        self.update = update
        self.workspace = workspace
        self.reward_contract = reward_contract
        self.checkpoint_state_writer = checkpoint_state_writer
        self.published_steps: set[int] = set()

    def publish(
        self,
        checkpoint: Path,
        *,
        step: int,
        interrupted: bool = False,
        checkpoint_state_writer: Callable[[Path], None] | None = None,
    ) -> None:
        checkpoint = checkpoint.resolve()
        writer = checkpoint_state_writer or self.checkpoint_state_writer
        if writer is not None:
            writer(checkpoint)
        if self.reward_contract is not None:
            from ...reward_recovery import retain_reward_contract

            retain_reward_contract(checkpoint, self.reward_contract)
        publish_checkpoint_views(
            self.context,
            checkpoint,
            model=self.model,
            technique=self.technique,
            settings=self.settings,
            update=self.update,
            workspace=self.workspace,
            interrupted=interrupted,
        )
        self.published_steps.add(step)


def checkpoint_callback_type(
    context: RunContext,
    imports: Mapping[str, Any],
    *,
    model: ModelVariant,
    technique: Technique,
    settings: Any,
    update: ParameterUpdatePlan,
    workspace: Path,
    reward_contract: str | None = None,
    checkpoint_state_writer: Callable[[Path], None] | None = None,
    publisher: CheckpointPublisher | None = None,
) -> type[Any]:
    """Create a callback that publishes both views after a trainer save.

    The callback only projects a loadable model view for adapter updates. Full
    parameter checkpoints remain recovery-only until a backend explicitly
    attests that its checkpoint representation is safe to load as a model.
    Passing ``publisher`` shares its record of published steps with a later
    cancellation save.
    """

    parent = imports["TrainerCallback"]
    shared = publisher or CheckpointPublisher(
        context,
        model=model,
        technique=technique,
        settings=settings,
        update=update,
        workspace=workspace,
        reward_contract=reward_contract,
        checkpoint_state_writer=checkpoint_state_writer,
    )

    class CheckpointPublicationCallback(parent):
        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            del kwargs
            step = int(getattr(state, "global_step", 0))
            if step < 1 or step in shared.published_steps:
                return control
            output_dir = Path(str(args.output_dir)).resolve()
            latest = imports["get_last_checkpoint"](str(output_dir))
            if latest is None:
                context.event("checkpoint_publication_unavailable", {"technique": technique, "global_step": step})
                return control
            shared.publish(Path(latest), step=step)
            return control

    return CheckpointPublicationCallback


def trainer_arguments(
    loop: TrainingLoop,
    output_dir: Path,
    *,
    precision: TrainingPrecision = "bf16",
) -> dict[str, Any]:
    """Transformers trainer arguments; ``fp16`` selects float16 autocast with dynamic loss scaling."""

    if precision not in {"bf16", "fp16"}:
        raise ValueError("TRL training precision must be 'bf16' or 'fp16'")
    arguments: dict[str, Any] = {
        "output_dir": str(output_dir),
        "max_steps": loop.max_steps,
        "per_device_train_batch_size": loop.per_device_batch_size,
        "gradient_accumulation_steps": loop.gradient_accumulation_steps,
        "learning_rate": loop.learning_rate,
        "warmup_steps": math.ceil(loop.max_steps * loop.warmup_ratio),
        "lr_scheduler_type": loop.lr_scheduler_type,
        "max_grad_norm": loop.max_grad_norm,
        "logging_strategy": "steps",
        "logging_steps": loop.logging_steps,
        "logging_first_step": True,
        "save_strategy": "no" if loop.checkpoint_steps == 0 else "steps",
        "save_total_limit": loop.checkpoint_limit,
        "seed": loop.seed,
        "data_seed": loop.seed,
        "gradient_checkpointing": loop.gradient_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "bf16": precision == "bf16",
        "fp16": precision == "fp16",
        "use_cache": False,
        "report_to": "none",
        "disable_tqdm": True,
        "dataloader_pin_memory": True,
        "remove_unused_columns": True,
        "max_length": loop.max_length,
    }
    if loop.checkpoint_steps > 0:
        arguments["save_steps"] = loop.checkpoint_steps
    return arguments


_ADAPTER_WEIGHTS = re.compile(r"adapter_model(?:-\d+-of-\d+)?\.(?:safetensors|bin)(?:\.index\.json)?")
_ADAPTER_INTERFACE = frozenset(
    {
        "adapter_config.json",
        "model-variant.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "tokenizer.tiktoken",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "vocab.txt",
        "merges.txt",
        "spiece.model",
        "sentencepiece.bpe.model",
        "chat_template.jinja",
        "chat_template.json",
        "generation_config.json",
    }
)


def _adapter_files(directory: Path) -> Iterator[Path]:
    """Keep PEFT and model-interface files. New trainer state stays private to recovery."""

    validate_adapter_only_directory(directory)
    for source in directory.iterdir():
        if not source.is_file():
            continue
        if source.name in _ADAPTER_INTERFACE or _ADAPTER_WEIGHTS.fullmatch(source.name):
            yield source
        elif source.name.startswith(("model-", "pytorch_model")):
            raise RuntimeError(f"LoRA checkpoint contains full base-model weights: {source.name}")


def _install_adapter_view(temporary: Path, destination: Path) -> None:
    validate_adapter_only_directory(temporary)
    if destination.exists():
        shutil.rmtree(destination)
    temporary.rename(destination)


def _project_checkpoint_model_view(checkpoint: Path, destination: Path) -> Path:
    """Copy loadable files without changing the trainer's recovery checkpoint."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        temporary = Path(staging) / "model"
        temporary.mkdir()
        for source in _adapter_files(checkpoint):
            shutil.copy2(source, temporary / source.name)
        _install_adapter_view(temporary, destination)
    return destination.resolve()


def publish_checkpoint_views(
    context: RunContext,
    checkpoint: Path,
    *,
    model: ModelVariant,
    technique: Literal["sft", "dpo", "grpo", "dapo", "olmo3", "sampo", "gdpo", "capo", "distill"],
    settings: Any,
    update: ParameterUpdatePlan,
    workspace: Path,
    interrupted: bool,
) -> None:
    """Publish a recovery view and, for LoRA, a paired loadable model view."""

    checkpoint = checkpoint.resolve()
    if isinstance(update, LoRAUpdate | QLoRAUpdate):
        validate_adapter_only_directory(checkpoint, require_recovery_state=True)
    try:
        trainer_state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
        checkpoint_step = trainer_state["global_step"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise RuntimeError(f"recovery checkpoint has invalid trainer state: {checkpoint}") from error
    if isinstance(checkpoint_step, bool) or not isinstance(checkpoint_step, int) or checkpoint_step < 0:
        raise RuntimeError(f"recovery checkpoint has invalid global_step: {checkpoint}")
    snapshot_id = f"{context.run_id}/step-{checkpoint_step:08d}"
    metadata = {
        "technique": technique,
        "model_variant_id": model.id,
        "training_settings_id": settings.id,
        "training_settings_revision": settings.revision,
        "parameter_update_kind": update.kind,
        "global_step": checkpoint_step,
        "checkpoint_step": checkpoint_step,
        "checkpoint_snapshot_id": snapshot_id,
    }
    recovery_ref = LocalArtifactRef(checkpoint, _digest_path(checkpoint))
    context.artifact(
        ProducedArtifact(
            name=f"training/{model.id}/{technique}/checkpoint-{checkpoint_step:08d}/recovery",
            kind="training-checkpoint",
            reference=recovery_ref,
            metadata={**metadata, "checkpoint_view": "recovery", "interrupted": interrupted},
            role="recovery",
        )
    )
    if isinstance(update, LoRAUpdate | QLoRAUpdate):
        destination = workspace / "checkpoints" / f"step-{checkpoint_step:08d}" / "model"
        model_dir = _project_checkpoint_model_view(checkpoint, destination)
        model_ref = LocalArtifactRef(model_dir, _digest_path(model_dir))
        context.artifact(
            ProducedArtifact(
                name=f"training/{model.id}/{technique}/checkpoint-{checkpoint_step:08d}/model",
                kind="model-adapter",
                reference=model_ref,
                metadata={**metadata, "checkpoint_view": "model", "interrupted": interrupted},
                role="checkpoint-model",
            )
        )
    curriculum_snapshot = checkpoint / CURRICULUM_SNAPSHOT_NAME
    if curriculum_snapshot.is_file():
        # A small standalone view of the adaptive-curriculum controller state at this
        # step, so another run can warm-start from it without fetching the recovery view.
        curriculum_dir = workspace / "checkpoints" / f"step-{checkpoint_step:08d}" / "curriculum"
        curriculum_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(curriculum_snapshot, curriculum_dir / CURRICULUM_SNAPSHOT_NAME)
        context.artifact(
            ProducedArtifact(
                name=f"training/{model.id}/{technique}/checkpoint-{checkpoint_step:08d}/curriculum",
                kind="adaptive-curriculum-state",
                reference=LocalArtifactRef(curriculum_dir, _digest_path(curriculum_dir)),
                metadata={**metadata, "checkpoint_view": "curriculum", "interrupted": interrupted},
                role="checkpoint-curriculum",
            )
        )
    context.event(
        "checkpoint_saved",
        {
            "technique": technique,
            "global_step": checkpoint_step,
            "checkpoint_snapshot_id": snapshot_id,
            "recovery_only": not isinstance(update, LoRAUpdate | QLoRAUpdate),
            "model_view_published": isinstance(update, LoRAUpdate | QLoRAUpdate),
            "curriculum_view_published": curriculum_snapshot.is_file(),
            "interrupted": interrupted,
        },
    )


@contextmanager
def trainer_lifecycle(trainer: Any) -> Iterator[None]:
    """Close the rollout runtime and Accelerate after success or failure.

    A shutdown failure never replaces the training error that caused the shutdown;
    it is attached to that error as a note.
    """
    try:
        yield
    except BaseException as error:
        try:
            _close_trainer_runtimes(trainer)
        except BaseException as cleanup:
            error.add_note(f"rollout runtime shutdown also failed: {type(cleanup).__name__}: {cleanup}")
        raise
    else:
        _close_trainer_runtimes(trainer)


def _close_trainer_runtimes(trainer: Any) -> None:
    runtime = getattr(trainer, "_posttrain_async_collection_runtime", None)
    try:
        if runtime is not None:
            # Closing a colocated engine wakes it first; release the trainer's cached
            # allocations so a small GPU has room for that wake.
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
            runtime.close()
    finally:
        trainer.accelerator.end_training()


def publish_interrupted_recovery_checkpoint(
    context: RunContext,
    trainer: Any,
    *,
    technique: Literal["sft", "dpo", "grpo", "dapo", "olmo3", "sampo", "gdpo", "capo", "distill"],
    model: ModelVariant,
    settings: Any,
    update: ParameterUpdatePlan,
    imports: Mapping[str, Any],
    checkpoint_state_writer: Callable[[Path], None] | None = None,
) -> Path | None:
    """Publish the latest complete TRL checkpoint while an interrupted run still owns its workspace."""

    latest = imports["get_last_checkpoint"](trainer.args.output_dir)
    if latest is None:
        context.event("recovery_checkpoint_unavailable", {"technique": technique})
        return None
    checkpoint = Path(latest).resolve()
    if checkpoint_state_writer is not None:
        checkpoint_state_writer(checkpoint)
    publish_checkpoint_views(
        context,
        checkpoint,
        model=model,
        technique=technique,
        settings=settings,
        update=update,
        workspace=trainer.args.output_dir and Path(trainer.args.output_dir).parent,
        interrupted=True,
    )
    return checkpoint


def preserve_recovery_checkpoint_after_error(
    context: RunContext,
    trainer: Any,
    error: BaseException,
    *,
    technique: Literal["sft", "dpo", "grpo", "dapo", "olmo3", "sampo", "gdpo", "capo", "distill"],
    model: ModelVariant,
    settings: Any,
    update: ParameterUpdatePlan,
    imports: Mapping[str, Any],
    checkpoint_state_writer: Callable[[Path], None] | None = None,
) -> None:
    """Best-effort retention that never replaces the original training failure."""

    try:
        publish_interrupted_recovery_checkpoint(
            context,
            trainer,
            technique=technique,
            model=model,
            settings=settings,
            update=update,
            imports=imports,
            checkpoint_state_writer=checkpoint_state_writer,
        )
    except BaseException as checkpoint_error:
        error.add_note(f"failed to retain the latest recovery checkpoint: {checkpoint_error!r}")


def _digest_path(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_file():
        digest.update(path.read_bytes())
        return digest.hexdigest()
    for child in sorted(item for item in path.rglob("*") if item.is_file()):
        digest.update(child.relative_to(path).as_posix().encode())
        digest.update(b"\0")
        with child.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def finish_training(
    context: RunContext,
    trainer: Any,
    train_output: Any,
    tokenizer: Any,
    workspace: Path,
    technique: Literal["sft", "dpo", "grpo", "dapo", "olmo3", "sampo", "gdpo", "capo", "distill"],
    update: ParameterUpdatePlan,
    imports: dict[str, Any],
) -> BackendTrainingResult:
    model_dir = workspace / ("weights" if isinstance(update, FullParameterUpdate) else "adapter")
    if isinstance(update, LoRAUpdate | QLoRAUpdate):
        # Trainer.save_model also writes training_args.bin and a model card.
        # Move only model files out of a disposable export, never out of a checkpoint.
        with TemporaryDirectory(dir=workspace) as staging:
            export = Path(staging)
            trainer.save_model(export)
            temporary = export / "model"
            temporary.mkdir()
            for source in _adapter_files(export):
                source.replace(temporary / source.name)
            tokenizer.save_pretrained(temporary)
            _install_adapter_view(temporary, model_dir)
    else:
        trainer.save_model(model_dir)
        tokenizer.save_pretrained(model_dir)
    latest = imports["get_last_checkpoint"](trainer.args.output_dir)
    latest_path = Path(latest).resolve() if latest is not None else None
    if isinstance(update, LoRAUpdate | QLoRAUpdate):
        validate_adapter_only_directory(model_dir)
        if latest_path is not None:
            validate_adapter_only_directory(latest_path, require_recovery_state=True)
    metrics = train_output.metrics
    summary = TrainingSummary(
        global_step=int(trainer.state.global_step),
        train_loss=float(metrics["train_loss"]),
        runtime_seconds=float(metrics["train_runtime"]),
        samples_per_second=float(metrics["train_samples_per_second"]),
        steps_per_second=float(metrics["train_steps_per_second"]),
    )
    summary_file = workspace / "training-summary.json"
    summary_file.write_text(
        json.dumps(
            {
                "technique": technique,
                "summary": {
                    "global_step": summary.global_step,
                    "train_loss": summary.train_loss,
                    "runtime_seconds": summary.runtime_seconds,
                    "samples_per_second": summary.samples_per_second,
                    "steps_per_second": summary.steps_per_second,
                },
                "log_history": trainer.state.log_history,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    torch = imports["torch"]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        context.metrics({"train/peak_gpu_memory_gib": torch.cuda.max_memory_allocated() / (1024**3)})
    return BackendTrainingResult(
        summary,
        model_dir,
        latest_path,
        summary_file,
    )


__all__ = [
    "BackendTrainingResult",
    "callback_type",
    "CheckpointPublisher",
    "Technique",
    "checkpoint_callback_type",
    "emit_parameter_counts",
    "emit_runtime_versions",
    "finish_training",
    "framework_imports",
    "load_processor",
    "load_tokenizer",
    "load_trainable_model",
    "preserve_recovery_checkpoint_after_error",
    "publish_checkpoint_views",
    "publish_interrupted_recovery_checkpoint",
    "trainer_lifecycle",
    "trainer_arguments",
    "vllm_rollout_options",
]
