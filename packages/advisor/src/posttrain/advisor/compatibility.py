"""Compatibility and qualified-optimization rules over a run's recorded selections.

Each rule names a setting, the runtime or hardware fact it conflicts with, and
the measurement or failure behind it. Evidence documents:

- ``docs/plan/agentic-workload-inference-optimization.md`` (agentic rollouts)
- ``docs/plan/vllm-inference-optimization-platform.md`` (attention, MTP, DSpark, TurboQuant)
- ``docs/architecture/vllm-inference-optimization.md`` (batch invariance costs and defects)
- ``docs/tooling/trl/README.md`` and ``docs/plan/trl-lora-policy-parity.md`` (TRL rollouts)
- ``docs/plan/trl-mtp-turboquant.md`` (Qwen3.5 MTP and TurboQuant quality)

Errors are for settings that silently break correctness or undo a measured
optimization above 10%; the binding can acknowledge them with a reason like
the performance rules. Warnings are measured but smaller or conditional costs.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any

from posttrain.common import ConfigurationIssue
from posttrain.common.validation import ConfigurationSeverity

from .snapshot import (
    Seat,
    Snapshot,
    backend_name,
    environment_seat,
    inference_seats,
    integer,
    items,
    mapping,
    number,
    served_model,
    target,
    training_seat,
)

_ACKNOWLEDGE = (
    "If this is deliberate, acknowledge {code} in the binding's performance_acknowledgements with the reason."
)
_GENERATION = frozenset({"rollout", "eval", "screen", "teacher-score", "smoke", "judge"})
_SM120 = frozenset({"RTXPRO4500", "RTXPRO6000"})
# The CarbonTeq fork release that keeps hybrid models' multi-turn prefixes reusable
# and carries the SM120 batch-invariance kernels.
_CONTINUATION_FIX = (0, 29, 1, 3)
# The CarbonTeq fork on vLLM v0.35 (Posttrain 0.5.0): Qwen3.5 batch invariance
# holds with prefix caching, multi-turn reuse and DFlash, and SM120_FA4 is
# batch-invariant. FlashAttention 2 under full CUDA graphs is not.
_V035_FORK = (0, 35, 0, 0)
# The vLLM every Posttrain job image of this framework release installs
# (`[tool.posttrain.vllm]` in packages/serve/pyproject.toml; a test keeps them equal).
# A binding's `backend` label records what its runs used; jobs packed today run this.
# None evaluates labels as recorded, for analysing historical selections.
RUNTIME_VLLM_VERSION: tuple[int, ...] | None = (0, 35, 0, 10_001)
RUNTIME_VLLM_LABEL = "vllm@0.35.0.post1"
_HYBRID_FAMILIES = frozenset({"lfm2.5", "qwen3.5", "gemma4"})
# Families with Gated-DeltaNet linear-attention layers: vLLM's chunked kernel
# rejects float32 inputs ("ChunkGatedDeltaRuleFunction does not support float32").
_GATED_DELTANET_FAMILIES = frozenset({"qwen3.5"})
# Attention backends whose kernels take float16/bfloat16 only (no float32).
_HALF_ONLY_ATTENTION = frozenset({"FLASH_ATTN", "FLASHINFER", "SM120_FA4"})
_ONLINE_RL = frozenset({"train.grpo", "train.sampo", "train.gdpo", "train.capo"})
_INVARIANCE_UNSUPPORTED = frozenset({"olmo-hybrid", "bailing"})
_PINNED_DSPARK_BACKEND = "vllm@62f6de733d7ae63b759329993bc209e67afdf431"
_PARITY_LIMIT = 0.05
# TRL 1.20 options that Posttrain still accepts but that no longer change training.
_TRL_NO_OP_OPTIONS: Mapping[str, str] = {
    "logits_chunk_size": "TRL 1.20 computes completion log-probs with its fused LM-head kernel and ignores the chunk size",
}
# veRL rollout keys the rollout inference binding (or Posttrain's worker) already selects.
_VERL_ROLLOUT_KEYS = frozenset(
    {
        "gpu_memory_utilization",
        "max_model_len",
        "max_num_batched_tokens",
        "max_num_seqs",
        "free_cache_engine",
        "enable_sleep_mode",
        "enforce_eager",
        "enable_prefix_caching",
        "dtype",
    }
)
# Qualified draft models by served base checkpoint: (method, draft repo, evidence).
QUALIFIED_DRAFTERS: Mapping[str, tuple[tuple[str, str, str], ...]] = {
    "google/gemma-4-12B-it": (
        (
            "mtp",
            "google/gemma-4-12B-it-assistant",
            "MTP-2 raised Gemma 4 12B decode from 181.4 to 253.9 tok/s (+40%) at concurrency 4",
        ),
        ("dspark", "deepseek-ai/dspark_gemma4_12b_block7", "a DSpark block drafter is qualified for Gemma 4 12B"),
    ),
    "google/gemma-4-31B-it": (
        ("mtp", "google/gemma-4-31B-it-assistant", "a paired MTP assistant is published for this checkpoint"),
    ),
    "google/gemma-4-E4B-it": (
        ("mtp", "google/gemma-4-E4B-it-assistant", "a paired MTP assistant is published for this checkpoint"),
    ),
    "google/gemma-4-E2B-it": (
        ("mtp", "google/gemma-4-E2B-it-assistant", "a paired MTP assistant is published for this checkpoint"),
    ),
    "Nanbeige/Nanbeige4.2-3B": (
        ("dspark", "Nanbeige/Nanbeige4.2-3B-DSpark", "a DSpark drafter is qualified for Nanbeige 4.2 3B"),
    ),
}
_NATIVE_MTP_EVIDENCE = "Qwen3.5 native MTP heads accepted 86% of drafts on the 0.8B rollout qualification"


def _issue(
    seat: Seat,
    code: str,
    severity: ConfigurationSeverity,
    path: str,
    message: str,
    hint: str,
    related: tuple[str, ...] = (),
) -> ConfigurationIssue:
    acknowledgements = mapping(seat.resolved.get("performance_acknowledgements"))
    reason = acknowledgements.get(code)
    if severity in {"error", "warning"} and isinstance(reason, str) and reason.strip():
        return ConfigurationIssue(
            code, "info", "static", seat.role, path, f"{message} Acknowledged by {seat.label}: {reason}", None, related
        )
    if severity == "error":
        hint = f"{hint} {_ACKNOWLEDGE.format(code=code)}"
    return ConfigurationIssue(code, severity, "static", seat.role, path, message, hint, related)


def backend_version(backend: object) -> tuple[int, ...] | None:
    """``vllm@0.29.1.dev3`` -> (0, 29, 1, 3); releases sort after their dev builds, post releases after both.

    ``vllm@0.35.0`` -> (0, 35, 0, 10_000) and ``vllm@0.35.0.post1`` -> (0, 35, 0, 10_001).
    """

    if not isinstance(backend, str) or "@" not in backend:
        return None
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\.dev(\d+)|\.post(\d+))?(?:\+.*)?", backend.split("@", 1)[1].strip())
    if match is None:
        return None
    major, minor, patch, dev, post = match.groups()
    order = int(dev) if dev is not None else 10_000 + (int(post) if post is not None else 0)
    return (int(major), int(minor), int(patch), order)


def effective_backend_version(backend: object) -> tuple[int, ...] | None:
    """The vLLM version a job packed now runs: the label, unless the packaged runtime is newer or it is unparseable."""

    recorded = backend_version(backend)
    if RUNTIME_VLLM_VERSION is None:
        return recorded
    if recorded is None or recorded < RUNTIME_VLLM_VERSION:
        return RUNTIME_VLLM_VERSION
    return recorded


def _speculative(engine: Mapping[str, Any]) -> Mapping[str, Any] | None:
    value = engine.get("speculative_config", engine.get("speculative"))
    return value if isinstance(value, Mapping) else None


def compatibility_findings(snapshot: Snapshot) -> tuple[ConfigurationIssue, ...]:
    issues: list[ConfigurationIssue] = []
    for seat in inference_seats(snapshot):
        if backend_name(seat.resolved.get("backend")) != "vllm":
            continue
        issues.extend(_binding_findings(snapshot, seat))
    issues.extend(_training_findings(snapshot))
    return tuple(issues)


def _binding_findings(snapshot: Snapshot, seat: Seat) -> Iterator[ConfigurationIssue]:
    role = seat.role
    engine: Mapping[str, Any] = seat.resolved["engine"]
    purposes = set(items(seat.resolved.get("purpose")))
    generates = bool(purposes & _GENERATION)
    rollout = "rollout" in purposes
    model = served_model(snapshot, seat)
    family = model.get("family")
    capabilities = mapping(model.get("capabilities"))
    target_entry = mapping(target(snapshot, seat.resolved.get("target_id")))
    hardware = mapping(target_entry.get("hardware"))
    accelerator = hardware.get("accelerator_model")
    architecture = hardware.get("gpu_architecture")
    backend = seat.resolved.get("backend")
    version = effective_backend_version(backend)
    recorded_version = backend_version(backend)
    if RUNTIME_VLLM_VERSION is not None and (recorded_version is None or recorded_version < RUNTIME_VLLM_VERSION):
        yield ConfigurationIssue(
            "VLLM_BACKEND_LABEL_STALE",
            "info",
            "static",
            role,
            f"{role}.backend",
            f"the binding records {backend}, but jobs packed with this framework release run {RUNTIME_VLLM_LABEL}; "
            f"version-dependent checks use {RUNTIME_VLLM_LABEL}",
            "Select or add a binding revision recorded on the current vLLM when its runs should be reproducible "
            "from the label alone.",
        )
    speculative = _speculative(engine)
    method = speculative.get("method") if speculative is not None else None
    kv_cache_dtype = engine.get("kv_cache_dtype")
    turboquant = isinstance(kv_cache_dtype, str) and kv_cache_dtype.startswith("turboquant_")
    flash = integer(engine.get("flash_attn_version"))
    priority = [value for value in items(engine.get("attention_backend_priority")) if isinstance(value, str)]
    max_num_seqs = integer(engine.get("max_num_seqs"))
    max_model_len = integer(engine.get("max_model_len"))
    invariant = engine.get("batch_invariant") is True

    if family in _GATED_DELTANET_FAMILIES and engine.get("dtype") in {"float32", "float"}:
        yield _issue(
            seat,
            "VLLM_FLOAT32_UNSUPPORTED_FOR_GATED_DELTANET",
            "error",
            f"{role}.engine.dtype",
            f"{family} has Gated-DeltaNet linear-attention layers, and vLLM's chunked Gated-DeltaNet prefill kernel "
            "rejects float32 (it asserts at the first prefill on vllm 0.29.1.dev4, docs/plan/fp16-training-precision.md)",
            "Use dtype bfloat16 or float16 for this model.",
        )

    dtype = engine.get("dtype")
    if dtype in {"float32", "float"}:
        unsupported = []
        if flash is not None or any(backend in _HALF_ONLY_ATTENTION for backend in priority):
            unsupported.append(
                "the selected FlashAttention/FlashInfer/SM120_FA4 attention accepts float16 and bfloat16 only"
            )
        training = training_seat(snapshot)
        trained_lora = (
            rollout
            and training is not None
            and mapping(training.resolved.get("parameter_update")).get("kind") in {"lora", "qlora"}
        )
        if engine.get("weight_sync_mode") == "lora" or trained_lora:
            unsupported.append("the Punica LoRA shrink kernel accepts float16 and bfloat16 inputs only")
        if unsupported:
            yield _issue(
                seat,
                "VLLM_FLOAT32_KERNEL_UNSUPPORTED",
                "error",
                f"{role}.engine.dtype",
                "float32 cannot run on this engine: " + "; ".join(unsupported) + " (vLLM fork f09e4479)",
                "Use dtype bfloat16 or float16, or a Triton attention backend without LoRA for a float32 reference.",
            )
    if dtype in {"float16", "half"}:
        fallbacks = []
        if invariant and accelerator in _SM120:
            fallbacks.append(
                "the SM120 batch-invariant GEMM shape table and generic rule are tuned for bfloat16 only, so float16 "
                "GEMMs use the untuned default persistent configuration"
            )
        if family in _GATED_DELTANET_FAMILIES:
            fallbacks.append(
                "the fused CUDA Gated-DeltaNet decode kernel requires bfloat16, so decode uses the Triton kernel "
                "(no throughput loss measured for Qwen3.5-0.8B at 64 requests on an RTX 3070 Ti)"
            )
        if fallbacks:
            yield _issue(
                seat,
                "VLLM_FLOAT16_BF16_ONLY_KERNEL",
                "warning",
                f"{role}.engine.dtype",
                "float16 leaves a bfloat16-only kernel: " + "; ".join(fallbacks) + " (vLLM fork f09e4479, "
                "docs/plan/fp16-training-precision.md)",
                "Measure rollout throughput at float16 against bfloat16 with the same engine before a long run.",
            )

    # Attention backends.
    if accelerator in _SM120 and flash == 4:
        yield _issue(
            seat,
            "VLLM_NATIVE_FA4_UNSUPPORTED_ON_SM120",
            "error",
            f"{role}.engine.flash_attn_version",
            f"native vLLM FlashAttention 4 does not support SM120 target {accelerator} (it rejects paged KV); the "
            "separately qualified extracted SM120 kernel is not the native FLASH_ATTN backend",
            "Set flash_attn_version to 2 or select a runtime with a qualified SM120 attention backend.",
            (f"{role}.target_id",),
        )
    elif flash == 3 and architecture not in {None, "hopper"}:
        yield _issue(
            seat,
            "FLASH_ATTN_VERSION_UNSUPPORTED_ARCH",
            "warning",
            f"{role}.engine.flash_attn_version",
            f"FlashAttention 3 is Hopper-only; on {architecture} vLLM falls back to FlashAttention 2 with a warning",
            "Set flash_attn_version to 2 so the recorded setting matches what runs.",
        )
    elif flash == 4 and architecture == "ampere":
        yield _issue(
            seat,
            "FLASH_ATTN_VERSION_UNSUPPORTED_ARCH",
            "warning",
            f"{role}.engine.flash_attn_version",
            "FlashAttention 4 does not support Ampere; vLLM falls back to FlashAttention 2 with a warning",
            "Set flash_attn_version to 2 so the recorded setting matches what runs.",
        )
    if turboquant and flash is not None and flash >= 3:
        yield _issue(
            seat,
            "VLLM_TURBOQUANT_FLASH_ATTN_INCOMPATIBLE",
            "error",
            f"{role}.engine.flash_attn_version",
            f"TurboQuant KV cache cannot be compiled with FlashAttention {flash}; the runtime requires FlashAttention 2 "
            "for TurboQuant boundary layers",
            "Set flash_attn_version to 2 or select a non-TurboQuant KV-cache dtype.",
            (f"{role}.engine.kv_cache_dtype",),
        )
    if family == "gemma4" and "SM120_FA4" in priority:
        yield _issue(
            seat,
            "VLLM_SM120_FA4_ON_GEMMA",
            "error",
            f"{role}.engine.attention_backend_priority",
            "the extracted SM120 FA4 kernel cannot hold Gemma 4's 512-wide global attention heads in shared memory; "
            "both attempted extensions produced about 8 tok/s and corrupted text",
            "Use TRITON_ATTN for Gemma 4, as the qualified Gemma bindings do.",
        )
    if len(priority) > 1:
        yield _issue(
            seat,
            "ATTENTION_BACKEND_PRIORITY_TRUNCATED",
            "warning",
            f"{role}.engine.attention_backend_priority",
            f"only the first attention backend ({priority[0]}) is compiled into the engine; {', '.join(priority[1:])} "
            "are never used as fallbacks",
            "List one backend.",
        )

    # Hybrid-model prefix reuse across agentic turns.
    if (
        generates
        and environment_seat(snapshot) is not None  # multi-turn episodes continue earlier turns
        and family in _HYBRID_FAMILIES
        and version is not None
        and version < _CONTINUATION_FIX
        and engine.get("enable_prefix_caching") is not False
    ):
        busy = max_num_seqs is None or max_num_seqs >= 32
        yield _issue(
            seat,
            "VLLM_HYBRID_CONTINUATION_REUSE_MISSING",
            "error" if busy else "warning",
            f"{role}.backend",
            f"{backend} predates the CarbonTeq continuation fix, so each multi-turn {family} episode re-prefills the "
            "previous turn's generated tokens: at 32 concurrent episodes the fix made collections 1.17x faster, "
            "prefilled 78% fewer tokens and cut recomputed reusable context from 49.4% to 0.1%",
            "Select a binding on vllm@0.29.1.dev3 or later.",
        )

    # Prefix caching left to each vLLM version's default.
    if generates and "enable_prefix_caching" not in engine:
        yield _issue(
            seat,
            "VLLM_PREFIX_CACHING_IMPLICIT",
            "warning",
            f"{role}.engine.enable_prefix_caching",
            "prefix caching is not set, so it depends on the path's default (serving turns it on, TRL rollouts "
            "follow the vLLM version); the LFM2.5 replay served 80-89% of prompt tokens from the cache",
            "Set enable_prefix_caching: true.",
        )

    # TurboQuant.
    if turboquant and hardware.get("supports_turboquant") is False:
        yield _issue(
            seat,
            "TURBOQUANT_TARGET_UNSUPPORTED",
            "error",
            f"{role}.engine.kv_cache_dtype",
            f"target {target_entry.get('selection_id')} declares TurboQuant unsupported",
            "Use the native KV-cache dtype on this target.",
        )
    long_qwen = family == "qwen3.5" and (max_model_len or 0) >= 8_192
    if turboquant and long_qwen:
        yield _issue(
            seat,
            "TURBOQUANT_QUALITY_UNQUALIFIED",
            "warning",
            f"{role}.engine.kv_cache_dtype",
            "TurboQuant K8V4 gives about 2.67x KV capacity but missed beginning-of-context recall on Qwen3.5 at 8K, "
            "16K, 24K and 32.7K contexts",
            "Use the native KV cache for long Qwen3.5 contexts, or qualify recall for this workload.",
        )
    if not turboquant and hardware.get("supports_turboquant") is True and generates and not long_qwen:
        yield _issue(
            seat,
            "TURBOQUANT_AVAILABLE",
            "recommendation",
            f"{role}.engine.kv_cache_dtype",
            "the target supports TurboQuant KV cache (about 2.67x KV capacity) but this binding uses the native dtype",
            "Enable TurboQuant only after qualifying the model/backend/operation combination.",
        )
    if backend == _PINNED_DSPARK_BACKEND and family == "nanbeige4.2" and turboquant and method == "dspark":
        yield _issue(
            seat,
            "VLLM_DSPARK_TURBOQUANT_INCOMPATIBLE",
            "error",
            f"{role}.engine.speculative_config",
            "DSpark cannot be compiled with TurboQuant in vLLM 62f6de733: its non-causal draft attention is "
            "unsupported by the TurboQuant backend",
            "Use the native KV cache for DSpark.",
            (f"{role}.engine.kv_cache_dtype",),
        )

    # Precision and speculative decoding against declared capabilities.
    if model.get("weight_precision") == "bf16" and hardware.get("supports_bf16") is False:
        yield _issue(
            seat,
            "BF16_TARGET_UNSUPPORTED",
            "error",
            f"{role}.target_id",
            f"target {target_entry.get('selection_id')} declares BF16 unsupported for BF16 model weights",
            "Select a BF16-capable target.",
        )
    if (
        method == "mtp"
        and capabilities.get("mtp") is False
        and speculative is not None
        and "draft_model" not in speculative
    ):
        yield _issue(
            seat,
            "MTP_MODEL_CAPABILITY_MISSING",
            "error",
            f"{role}.engine.speculative_config",
            f"{seat.resolved.get('model_variant_id')} does not declare native MTP heads and no MTP draft model is set",
            "Select an MTP-capable variant, add its paired assistant as draft_model, or remove speculative decoding.",
        )
    if method == "mtp" and hardware.get("supports_mtp") is False:
        yield _issue(
            seat,
            "MTP_TARGET_UNSUPPORTED",
            "error",
            f"{role}.engine.speculative_config",
            f"target {target_entry.get('selection_id')} declares MTP unsupported",
            "Select an MTP-capable target or remove speculative decoding.",
        )
    if (
        purposes & {"rollout", "eval", "screen", "judge", "smoke"}
        and speculative is None
        and hardware.get("supports_mtp") is not False
    ):
        drafters = QUALIFIED_DRAFTERS.get(str(mapping(model.get("base")).get("repo_id")), ())
        if capabilities.get("mtp") is True and not drafters:
            drafters = (("mtp", "native MTP heads", _NATIVE_MTP_EVIDENCE),)
        if drafters:
            choices = "; ".join(f"{name} ({draft}): {evidence}" for name, draft, evidence in drafters)
            yield _issue(
                seat,
                "SPECULATIVE_DECODING_AVAILABLE",
                "warning",
                f"{role}.engine.speculative_config",
                f"this model has qualified speculative decoding that the binding does not use: {choices}"
                + ("; in RL rollouts acceptance falls as the policy drifts from the drafter" if rollout else ""),
                f"Add speculative_config with method {drafters[0][0]} and num_speculative_tokens 2"
                + (f" and draft_model {drafters[0][1]}" if drafters[0][1] != "native MTP heads" else "")
                + ", after checking acceptance at this concurrency.",
            )

    # Batch invariance.
    evaluates = bool(purposes & {"eval", "screen", "judge"}) and not rollout
    if evaluates and not invariant and max_num_seqs != 1:
        yield _issue(
            seat,
            "BATCH_INVARIANCE_OFF_FOR_EVALUATION",
            "warning",
            f"{role}.engine.batch_invariant",
            "batch invariance is off, so each request's logits depend on which other requests share its batch; "
            "repeated or compared evaluations are not reproducible even with fixed seeds. On the CarbonTeq fork "
            "invariance costs 1-7% decode throughput for Gemma 4 and LFM2.5 (about 10% for sub-1B models)",
            "Set engine batch_invariant: true on a vllm@0.29.1.dev3 or later binding for evaluations that are compared.",
        )
    if invariant and (version is None or version < _CONTINUATION_FIX):
        yield _issue(
            seat,
            "BATCH_INVARIANCE_UNTUNED_RUNTIME",
            "error",
            f"{role}.engine.batch_invariant",
            f"{backend} lacks the tuned SM120 batch-invariant kernels; untuned invariant kernels cost 46-73% "
            "decode throughput against 1-10% on the fork",
            "Use a vllm@0.29.1.dev3 or later binding.",
            (f"{role}.backend",),
        )
    if invariant and family in _INVARIANCE_UNSUPPORTED:
        yield _issue(
            seat,
            "BATCH_INVARIANCE_UNVALIDATED_ARCH",
            "error",
            f"{role}.engine.batch_invariant",
            f"{family} is gated out of invariant mode; its kernels are not batch-invariant",
            "Turn batch_invariant off for this model.",
        )
    elif (
        invariant
        and family == "qwen3.5"
        and engine.get("enable_prefix_caching") is True
        and (version is None or version < _V035_FORK)
    ):
        yield _issue(
            seat,
            "BATCH_INVARIANCE_UNVALIDATED_ARCH",
            "warning",
            f"{role}.engine.batch_invariant",
            "Qwen3.5 gated-delta-net layers with prefix caching are not validated as batch-invariant",
            "Verify reproducibility for this binding, or turn prefix caching off where bit-exact results matter.",
        )
    v035 = version is not None and version >= _V035_FORK
    if invariant and (flash == 4 or "SM120_FA4" in priority) and not v035:
        yield _issue(
            seat,
            "BATCH_INVARIANCE_WITH_SM120_FA4",
            "error",
            f"{role}.engine.batch_invariant",
            "the SM120 FA4 kernel ignores batch-invariant mode and its launch-plan cache omits the tile shape, so "
            "results still vary with batch composition",
            "Use FlashAttention 2 or Triton attention with batch_invariant.",
        )
    if invariant and v035 and accelerator in _SM120 and (priority[:1] or [None])[0] not in {"SM120_FA4", "TRITON_ATTN"}:
        yield _issue(
            seat,
            "BATCH_INVARIANCE_ATTENTION_BACKEND",
            "recommendation",
            f"{role}.engine.attention_backend_priority",
            "on the v0.35 fork, FlashAttention 2 is not batch-invariant under full CUDA graphs, and SM120_FA4 is "
            "the fastest invariant backend on SM120 (Qwen3.5-4B rollouts with DFlash: 2,621 tokens/s against "
            "Triton's 2,514)",
            "Set attention_backend_priority: [SM120_FA4] (needs the vllm sm120 extra), or [TRITON_ATTN].",
        )


def _training_findings(snapshot: Snapshot) -> Iterator[ConfigurationIssue]:
    training = training_seat(snapshot)
    if training is None:
        return
    backend = backend_name(training.resolved.get("backend"))
    options = mapping(training.resolved.get("backend_options"))
    update = mapping(training.resolved.get("parameter_update"))
    rollout = next(
        (seat for seat in inference_seats(snapshot) if "rollout" in items(seat.resolved.get("purpose"))), None
    )
    engine: Mapping[str, Any] = rollout.resolved["engine"] if rollout is not None else {}
    role = rollout.role if rollout is not None else training.role
    colocated = engine.get("mode") == "colocate"
    family = served_model(snapshot, rollout).get("family") if rollout is not None else None

    def issue(code: str, severity: ConfigurationSeverity, path: str, message: str, hint: str) -> ConfigurationIssue:
        return _issue(rollout or training, code, severity, path, message, hint)

    precision = options.get("training_precision", "bf16")
    job = mapping(snapshot.get("job_definition")).get("kind")
    if backend == "trl" and (precision != "bf16" or options.get("logits_float32") is True) and job not in _ONLINE_RL:
        yield _issue(
            training,
            "TRL_PRECISION_UNQUALIFIED_FOR_JOB",
            "error",
            f"{training.role}.backend_options.training_precision",
            f"training_precision {precision} and logits_float32 are implemented for TRL online RL only, not {job}; "
            "the job fails when training starts",
            "Remove training_precision and logits_float32 from this training binding.",
        )
    if backend in {"trl", "verl"} and rollout is not None and precision == "fp16":
        rollout_dtype = engine.get("dtype")
        if rollout_dtype != "float16":
            default = "the checkpoint dtype" if backend == "trl" else "bfloat16 (the veRL default)"
            yield issue(
                "FP16_TRAINER_WITH_NON_FP16_ROLLOUT",
                "warning",
                f"{role}.engine.dtype",
                f"the trainer computes in float16 but the rollout samples in {rollout_dtype or default}; "
                "the sampler side then keeps its own rounding (Qwen3.5-0.8B offline: mean per-token log-prob gap "
                "0.0112 with a bf16 sampler against 0.0019 with float16 on both sides, "
                "docs/plan/fp16-training-precision.md)",
                "Set the rollout engine dtype to float16 to match training_precision fp16.",
            )
    if backend == "trl" and rollout is not None:
        if colocated and engine.get("sleep_during_optimization") is not True:
            yield issue(
                "TRL_COLOCATED_ROLLOUT_WITHOUT_SLEEP",
                "warning",
                f"{role}.engine.sleep_during_optimization",
                "the colocated rollout engine keeps its weights and KV cache resident during optimization, so the "
                "trainer and vLLM memory coexist",
                "Set sleep_during_optimization: true.",
            )
        execution = mapping(options.get("rollout_execution"))
        if execution:
            problems = []
            if engine.get("request_mode") != "async":
                problems.append("request_mode must be async")
            if not colocated:
                problems.append("mode must be colocate")
            if engine.get("sleep_during_optimization") is not True:
                problems.append("sleep_during_optimization must be true")
            workers, episodes = integer(execution.get("env_workers")), integer(execution.get("episodes_per_worker"))
            environment = environment_seat(snapshot)
            limit = integer(environment.resolved.get("max_concurrent")) if environment is not None else None
            if workers and episodes and limit is not None and limit < workers * episodes:
                problems.append(
                    f"the environment's max_concurrent {limit} is below {workers} x {episodes} worker slots"
                )
            if problems:
                yield issue(
                    "TRL_ROLLOUT_EXECUTION_INVALID",
                    "error",
                    f"{training.role}.backend_options.rollout_execution",
                    "native rollout workers are configured but "
                    + "; ".join(problems)
                    + "; the job fails when training starts",
                    "Fix the listed settings.",
                )
        elif colocated and environment_seat(snapshot) is not None and engine.get("request_mode") != "async":
            yield issue(
                "TRL_ROLLOUT_BATCH_REQUEST_MODE",
                "recommendation",
                f"{role}.engine.request_mode",
                "multi-turn tool episodes wait for the slowest episode of each batch; independent request admission "
                "was 2.49x faster at concurrency 32 than at 1",
                "Set request_mode: async with backend_options.rollout_execution worker slots.",
            )
        job = mapping(snapshot.get("job_definition")).get("kind")
        if options.get("use_liger_kernel") is True and job in {"train.gdpo", "train.capo"}:
            yield issue(
                "TRL_LIGER_UNQUALIFIED_FOR_ALGORITHM",
                "error",
                f"{training.role}.backend_options.use_liger_kernel",
                f"the Liger loss is not qualified with {job}; the job fails when training starts",
                "Set use_liger_kernel: false.",
            )
        if update.get("kind") == "qlora" and engine.get("weight_sync_mode") != "lora":
            yield issue(
                "QLORA_REQUIRES_LORA_WEIGHT_SYNC",
                "error",
                f"{role}.engine.weight_sync_mode",
                "a QLoRA policy synced as merged dense weights treats packed 4-bit storage as dense tensors",
                "Set weight_sync_mode: lora.",
            )
        prefix = engine.get("weight_name_prefix")
        if engine.get("weight_sync_mode") == "lora" and (
            (family == "qwen3.5" and prefix != "language_model.") or (family == "lfm2.5" and prefix is not None)
        ):
            yield issue(
                "WEIGHT_NAME_PREFIX_FAMILY_MISMATCH",
                "error",
                f"{role}.engine.weight_name_prefix",
                f"the LoRA weight names for {family} need prefix {'language_model.' if family == 'qwen3.5' else 'none'}, "
                f"got {prefix!r}; the adapter would not attach, and the first-rollout parity check cannot see it because "
                "fresh LoRA B matrices are zero",
                "Set weight_name_prefix to language_model. for Qwen3.5 and omit it for LFM2.5.",
            )
        limit = number(options.get("vllm_policy_parity_max_mean_logp_delta"))
        if limit is not None and limit > _PARITY_LIMIT:
            yield ConfigurationIssue(
                "POLICY_PARITY_LIMIT_RELAXED",
                "warning",
                "static",
                training.role,
                f"{training.role}.backend_options.vllm_policy_parity_max_mean_logp_delta",
                f"the first-rollout policy parity limit is {limit:g}, above the default {_PARITY_LIMIT:g}; healthy runs "
                "measured 0.006-0.014 and a broken actor measured 0.253",
                f"Keep the limit at {_PARITY_LIMIT:g} unless a measured mismatch is understood.",
            )
    if backend == "trl":
        for name, reason in _TRL_NO_OP_OPTIONS.items():
            if name in options:
                yield _issue(
                    training,
                    "TRL_OPTION_NO_OP",
                    "warning",
                    f"{training.role}.backend_options.{name}",
                    f"{name}={options[name]!r} has no effect: {reason}",
                    f"Remove {name} from the training binding.",
                )
    if backend == "verl":
        yield from _verl_override_findings(training, items(options.get("hydra_overrides")))
    if backend == "verl" and rollout is not None:
        if "enforce_eager" not in engine:
            yield issue(
                "VERL_ROLLOUT_EAGER_BY_DEFAULT",
                "error",
                f"{role}.engine.enforce_eager",
                "the veRL worker defaults enforce_eager to true when the binding omits it, disabling CUDA graphs; "
                "eager decode was 2.32x slower on the LFM2.5 rollout replay",
                "Set enforce_eager: false explicitly.",
            )
        if "enable_prefix_caching" not in engine:
            yield issue(
                "VERL_PREFIX_CACHING_OFF_BY_DEFAULT",
                "warning",
                f"{role}.engine.enable_prefix_caching",
                "the veRL worker turns prefix caching off when the binding omits it, so grouped and multi-turn "
                "prompts re-prefill shared context",
                "Set enable_prefix_caching explicitly; enable it once veRL LoRA weight syncs are qualified with it.",
            )
        if "max_num_seqs" not in engine:
            yield issue(
                "VERL_ROLLOUT_SEQS_DEFAULT_TO_GROUP",
                "warning",
                f"{role}.engine.max_num_seqs",
                "the veRL worker defaults max_num_seqs to num_generations, serializing a step's groups",
                "Set max_num_seqs to the step's rows (prompts x generations) or what fits.",
            )


def _verl_override_findings(
    training: Seat, overrides: tuple[object, ...] | list[object]
) -> Iterator[ConfigurationIssue]:
    """Raw veRL Hydra overrides that replace what a binding or Posttrain selects."""

    for raw in overrides:
        if not isinstance(raw, str) or "=" not in raw:
            continue
        key, value = raw.lstrip("+~").split("=", 1)
        path = f"{training.role}.backend_options.hydra_overrides"
        if key.startswith("actor_rollout_ref.rollout.") and key.rsplit(".", 1)[-1] in _VERL_ROLLOUT_KEYS:
            yield _issue(
                training,
                "VERL_HYDRA_OVERRIDE_SHADOWS_SELECTION",
                "warning",
                path,
                f"{raw} replaces the rollout inference binding's {key.rsplit('.', 1)[-1]}: raw overrides are applied "
                "after Posttrain translates the binding, so the binding no longer describes the engine that runs",
                "Set the value on the rollout inference binding instead of a Hydra override.",
            )
        elif key == "actor_rollout_ref.model.use_fused_kernels" and value.strip().lower() == "true":
            yield _issue(
                training,
                "VERL_HYDRA_OVERRIDE_SHADOWS_SELECTION",
                "warning",
                path,
                f"{raw} turns fused kernels back on; Posttrain pins the unfused scoring path its precision profiles "
                "qualify (veRL 0.10 made fused kernels its default)",
                "Drop the override unless the fused path was qualified for this job.",
            )


__all__ = [
    "QUALIFIED_DRAFTERS",
    "RUNTIME_VLLM_LABEL",
    "RUNTIME_VLLM_VERSION",
    "backend_version",
    "compatibility_findings",
    "effective_backend_version",
]
