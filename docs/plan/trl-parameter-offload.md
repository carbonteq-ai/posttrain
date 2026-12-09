# TRL trainer parameter offload during colocated rollouts

This ExecPlan is a living document. The sections `Progress`, `Surprises & Discoveries`, `Decision Log`, and
`Outcomes & Retrospective` must be kept up to date as work proceeds. It follows `docs/templates/PLAN.md`.

## Purpose / Big Picture

A TRL training job that runs its vLLM rollout engine on the same GPU as the trainer ("colocated") keeps two copies of
the model's base weights on that GPU between optimizer updates: the trainer's own copy (bf16, plus LoRA adapters and
optimizer state) and vLLM's copy. On the RTX PRO 6000 workstation a Qwen3.5-4B self-distillation run kept about 10 GB
of trainer memory resident while vLLM generated, which capped vLLM's KV cache (the per-token attention memory that
decides how many sequences can be generated at once) at about 56 GiB; with the trainer moved aside it could be about
66 GiB.

After this change a training binding can set the existing backend-neutral keys `runtime.parameter_offload: true`
(and optionally `runtime.optimizer_offload: true`) for the TRL backend. The trainer's model then moves to CPU memory
immediately before vLLM allocates its KV cache for a rollout, and moves back to the GPU immediately after vLLM releases
its memory ("sleeps") at the end of the rollout, before the next update. Training results are unchanged: the same
parameters, gradients and optimizer state are used; only their location between updates changes. The rollout engine's
KV budget (`kv_cache_memory_bytes` or `gpu_memory_utilization`) can then be raised by the freed amount, and
`posttrain settings suggest` accounts for it.

## Progress

- [x] (2026-12-09) Read the TRL backend, the TRL fork 1.20.0.dev2 (`/home/hammad/projects/trl-sdpo`, commit
  `ef3e0375`), vLLM fork `e7fc2e7b` start-up memory check, the advisor calculator, and the lab qualification pattern.
- [x] (2026-12-09) Offload controller and engine hooks (`packages/train/src/posttrain/train/backends/trl/parameter_offload.py`).
- [x] (2026-12-09) Request validation of the opt-in (`packages/train/src/posttrain/train/requests.py`).
- [x] (2026-12-09) Wired into GRPO-family online RL (`policy_optimization.py`) and self-distillation (`self_distillation.py`).
- [x] (2026-12-09) Advisor: offloaded trainer residual in `binding_task`; CLI `settings suggest --trainer-offload`.
- [x] (2026-12-09) Unit tests (23 in `packages/train/tests/test_trl_parameter_offload.py`, 2 advisor); ruff, pyright 0
  errors, lint-imports 9/9. Train/advisor suites with TRL installed (release venv, these sources first on
  `PYTHONPATH`): 1,243 passed, 1 environmental failure (that venv carries TRL 1.20.0.dev3, not the dev2 pin).
- [x] (2026-12-09) Direct real-model check (no vLLM, 8 GB card): Qwen3.5-0.8B LoRA after two AdamW steps, 1.46 GiB
  offloaded, 0.016 GiB left allocated, offload 0.18 s / restore 0.15 s (first offload 0.43 s while pinning), parameters
  and optimizer state bit-identical, next step trains.
- [x] (2026-12-09) Lab catalog `apps/lab/.posttrain/catalog/trl-offload-qualification.yaml`, work packages
  `qwen08b_gsm8k_trl_grpo_offload_{off,on}_8gb.yaml`, gates `trl-grpo-parameter-offload-off-8gb` and
  `trl-grpo-parameter-offload-8gb`; commit `48806378`.
- [x] (2026-12-09) TRL docs section (`docs/tooling/trl/README.md`) and CHANGELOG 0.5.0 entry.
- [x] (2026-12-09) Bucketed copies on a dedicated CUDA stream, overlapped with vLLM's weights wake (user request);
  before/after benchmark and offload-on rerun `665e6c73` (numbers in Outcomes). Two CUDA tests
  (`packages/train/tests/test_trl_parameter_offload_cuda.py`, marker `gpu`) pass on the 8 GB card.
- [x] (2026-12-09) GPU qualification on the local 8 GB card, published 0.5.0 TRL kind (TRL 1.20.0.dev3): off run
  `eec94050`, on run `3a8155bf`; both four updates, succeeded (numbers in Outcomes).

## Surprises & Discoveries

- Observation: vLLM checks at engine start that free device memory is at least `gpu_memory_utilization` times total
  memory, even when `kv_cache_memory_bytes` pins the KV size. So the trainer must also be off the GPU while the engine
  is constructed, not only during rollouts, or a raised budget fails at start-up.
  Evidence: `vllm/v1/worker/utils.py:request_memory` at vLLM fork `e7fc2e7b` raises "Free memory on device ... on
  startup is less than desired GPU memory utilization".
- Observation: the Hugging Face `Trainer` does not move a model loaded with `device_map={"": 0}` (it has
  `hf_device_map`), so a model moved to CPU before `GRPOTrainer(...)` stays there while TRL builds its colocated engine.
  Evidence: `transformers/trainer.py:_move_model_to_device` returns early when `hf_device_map` is set.
- Observation: Transformers refuses `.to()` on bitsandbytes-quantized models ("Bnb Quantized models don't support
  `.to` operation"), and a 4-bit base's `Params4bit` carry a separate quantization state.

## Decision Log

- Decision: Bucket copies per (device, dtype) into one flat pinned host buffer and, after the first restore, one flat
  device allocation (parameters become 256-byte-aligned views), and run them on a dedicated stream: the weights wake
  starts device-to-host copies, the KV-cache wake waits and swaps (re-copying tensors whose `_version` changed), and
  restore makes the compute stream wait instead of the host. Per-tensor copies remain the fallback without CUDA streams.
  Rationale: the user asked for these optimizations. Measured, the slot's PCIe ceiling (11.4/12.2 GB/s) was already
  nearly reached tensor by tensor, so the gain is overlap and fewer launches, not bandwidth. Layer-by-layer prefetch
  into the forward pass was not added (too invasive), and asynchronous RL is out of scope (user).
  Date/Author: 2026-12-09 / Claude.

- Decision: Reuse `TrainingRuntime.parameter_offload` / `optimizer_offload` (already used by veRL) rather than a TRL
  backend option. No product-baseline change: the keys already mean "keep parameters / optimizer state off the
  accelerator when the backend does not need them".
  Date/Author: 2026-12-09 / Claude.
- Decision: Hook at the vLLM engine boundary from Posttrain, without a TRL fork change. The controller wraps the
  colocated engine instance's `wake_up` and `sleep` methods: a wake that restores the KV cache (`tags` containing
  `kv_cache`, or no tags) first moves the trainer to CPU; a `sleep` first releases vLLM memory and then moves the
  trainer back. A weights-only wake (used for weight synchronization) does not move the trainer, because full-weight
  synchronization reads the trainer's parameters. This orders every transition so the trainer copy and the KV cache
  are never on the GPU together. The synchronous `vllm.LLM` (GRPO batch mode) and the asynchronous `AsyncLLM`
  (self-distillation's `LoRARolloutEngine.engine`) are both public engine objects with these methods.
  Date/Author: 2026-12-09 / Claude.
- Decision: Supported scope is GRPO-family online RL (GRPO, DAPO, OLMo 3, SAMPO, GDPO, CAPO) with colocated vLLM in
  batch request mode and `sleep_during_optimization: true`, and `train.self_distill`. Rejected at request validation:
  non-TRL-vLLM rollouts, server mode, sleep disabled, asynchronous `rollout_execution` (its `AsyncLLM` is private to the
  fork's session; follow-up), QLoRA (bitsandbytes 4-bit parameters cannot be moved with `.to`), more than one trainer
  process or tensor parallelism above 1 (not qualified), and techniques with no colocated rollout engine (SFT, DPO,
  on-policy distillation).
  Date/Author: 2026-12-09 / Claude.
- Decision: Move tensors by swapping `tensor.data` into reusable pinned CPU buffers. `Parameter` identity is preserved,
  so optimizer references, tied weights and PEFT adapters stay valid; pinned buffers make the copies run at PCIe
  speed and are reused on every offload.
  Date/Author: 2026-12-09 / Claude.

## Outcomes & Retrospective

Offload works in the 0.5.0 TRL path and trains as before. On the RTX 3070 Ti 8 GB with Qwen3.5-0.8B LoRA r8 GRPO on
GSM8K (four updates of 32 rollouts, same seed): the off arm (`eec94050`, 256 MiB KV) had 2,583 KV tokens at 0.78 peak
usage and ran 273.8 s; the on arm (`3a8155bf`, parameter and optimizer offload, 1.5 GiB KV) had 15,850 KV tokens (6.1x)
at 0.12 peak usage and ran 275.3 s. Step times were 62-79 s off against 65-73 s on; device memory plateaued near 4.9 GB
in both, so the KV cache took the trainer's place. Grad norms were 4.64/0.53/0.30/0.34 off and 4.31/0.38/0.33/0.37 on;
the sampler-trainer mean log-prob gap 0.0196/0.0126/0.0113/0.0123 off and 0.0182/0.0128/0.0118/0.0125 on, with the
importance-sampling ratio 1.000 in both, so the restored trainer scores tokens exactly as a resident one (rollouts
differ between arms because vLLM sampling depends on KV size and scheduling, so per-step losses differ by sampling
noise). Offload costs about 0.2 s each way per rollout call for this model (1.46 GiB at PCIe speed).

Copy optimizations (2026-12-09, same card, 1.46 GiB). Before: per-tensor offload 0.189 s and restore 0.138 s, both
blocking. After: an offload not overlapped is still 0.190 s (single DMA per dtype at the slot's 11.4 GB/s plus 46 ms of
`empty_cache`); begun at the weights wake it blocks 0.05-0.10 s; restore blocks 0.010 s while its 0.131 s copy
(12.0 GB/s) completes behind the trainer's host work. Every benchmark cycle restored parameters and AdamW state
bit-identically and the next step's loss matched. The offload-on rerun with these copies (`665e6c73`) reproduced the
first update exactly (rollouts, loss 0.000757, sampler-trainer gap 0.01824) with grad norm 4.278 against 4.312 (bf16
backward nondeterminism; full determinism is not selected), then stayed in the same band (gaps 0.0132/0.0127/0.0123,
IS ratio 1.000), with step times 61.7-70.9 s and 266.1 s in total against 275.3 s.

Remaining: asynchronous `rollout_execution` (its `AsyncLLM` is private to the fork's session) and QLoRA are rejected;
the 4B self-distillation run on the RTX PRO 6000 has not been run with offload yet. Both runs logged a CUDA
`cumem_allocator` "invalid argument" and a process-group `ValueError` after the success record, during interpreter
teardown; they predate this change (the same vLLM teardown) and did not affect results.

## Context and Orientation

Posttrain's TRL backend lives in `packages/train/src/posttrain/train/backends/trl/`. GRPO-family online RL is driven
by `policy_optimization.py:_run_online_rl`, which loads the model with `common.py:load_trainable_model` (on GPU 0),
composes a `GRPOTrainer` subclass from small wrappers (for example `cancellation.py:update_boundary_trainer_type`) and
calls `trainer.train()`. TRL's `CarbonTeqVLLMGeneration` (TRL fork `trl/generation/carbonteq_vllm.py`) owns the
colocated `vllm.LLM`: it is created inside the trainer constructor and put to sleep; each rollout calls
`llm.wake_up(tags=["weights"])` (inside weight sync), then `llm.wake_up(tags=["kv_cache"])`, generates, then
`llm.sleep(level)` (level 1 for LoRA weight sync, which keeps a CPU copy of the base, level 2 for full sync).

Self-distillation (`self_distillation.py:run_self_distillation`) runs explicit rounds: the student LoRA is served by
the TRL fork's `LoRARolloutEngine` (an `AsyncLLM` on its own event-loop thread, public as `host.engine.engine`),
rollouts run, `host.suspend()` puts vLLM to sleep (level 1), `MultiTurnSDPOTrainer.train_round` updates, and
`host.load_student()` wakes and hot-swaps the new adapter.

The training binding schema is `packages/train/src/posttrain/train/bindings.py:TrainingRuntime` with
`parameter_offload` and `optimizer_offload` booleans (catalog schema in `catalog_schema.py`). Requests are validated
in `packages/train/src/posttrain/train/requests.py` when a job is resolved, before launch.

The advisor (`packages/advisor/src/posttrain/advisor/`) estimates rollout engine settings. `review.py:binding_task`
sets `Task.colocated_trainer_gb` from `colocated_trainer_gb()` (two bf16 weight copies plus activations) for a
colocated rollout; `calculator.py:suggest` subtracts it from device memory before sizing the KV cache.

## Plan of Work

Add `parameter_offload.py` with `TrainerOffload` (offload/restore of parameters, buffers, gradients and optionally
optimizer state through pinned buffers; transition timing and residual-memory measurements; `bind_engine` for sync
and async engines) and `parameter_offload_trainer_type(parent, offload)` (moves the model to CPU before
`super().__init__` so the engine is built with the trainer off the GPU, then binds the engine and restores). Validate
the opt-in in `requests.py`. Wire both TRL drivers. In the advisor, when the training seat records TRL with
`runtime.parameter_offload`, use a small offloaded residual instead of the full trainer estimate. Add a lab catalog
file with two training bindings (offload off/on) and two work packages, one gate, and TRL docs.

## Concrete Steps

From the worktree root:

    uv run pytest packages/train/tests/test_trl_parameter_offload.py packages/advisor/tests -q
    uv run ruff check . && uv run pyright && uv run lint-imports

GPU qualification (8 GB card, one job at a time, from a clean committed detached worktree; see Validation).

## Validation and Acceptance

Unit tests show: wake/sleep ordering (offload happens before a KV wake and restore after sleep), weights-only wake
does not move the trainer, optimizer state moves only with `optimizer_offload`, identity and values of parameters are
preserved across a round trip, async engines are wrapped, and invalid selections are rejected with clear messages.

GPU acceptance: two Qwen3.5-0.8B LoRA GRPO runs on GSM8K with identical seed and settings, offload off and on, both
complete; with offload on the trainer's allocated memory during rollouts is near zero, the vLLM KV cache is larger
for the raised budget, losses and grad norms are finite and comparable, and step time overhead is reported.

## Idempotence and Recovery

All changes are additive and opt-in. A failed GPU run leaves only its run directory; rerun the same command.

## Artifacts and Notes

(Measured numbers are recorded in Outcomes.)

## Interfaces and Dependencies

`posttrain.train.backends.trl.parameter_offload.TrainerOffload(torch, *, parameters: bool, optimizer_state: bool,
context: RunContext | None)` with `track(modules, optimizer)`, `offload()`, `restore()`, `bind_engine(engine)`,
`summary()`. No dependency or lock changes; no TRL fork change.
