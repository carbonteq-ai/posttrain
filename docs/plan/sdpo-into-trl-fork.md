# Port multi-turn self-distillation (SDPO/CRSD) into the CarbonTeq TRL fork

This ExecPlan is a living document. The sections `Progress`, `Surprises & Discoveries`, `Decision Log`, and `Outcomes & Retrospective` must be kept up to date as work proceeds. It follows `docs/templates/PLAN.md` and the repository guide `AGENTS.md`.

Status: **Milestones 1–3 and 5 implemented and committed locally; Milestone 4 implemented in a payload copy and checked offline; release steps pending (2026-12-08).** The user approved D1–D5 on 2026-12-07. D2 was later replaced by a new fork release that merges upstream main (see the Decision Log). Milestone 0 shipped as `carbonteq-v1.20.0.dev1` (`6acc3e16`); this work becomes `1.20.0.dev2` in Posttrain 0.5.0.

## Purpose / Big Picture

The AutomationBench self-distillation runs (the "SD ablations", including the CRSD recipe) train Qwen3.5-4B and 9B LoRA adapters. The training code is not a library. It lives in an experiment payload as two large scripts: `.posttrain/state/automationbench-muted-grpo/payload-v2/runner/scripts/qualification/sdpo_online.py` (about 1,700 lines) and `sdpo_ab_runner.py` (about 4,200 lines). Every new run copies the payload, so trainer fixes and task policy change together. A loss change cannot be unit-tested on its own, and nobody else can reuse the trainer.

After this work, the generic trainer mechanics live in the CarbonTeq TRL fork (`carbonteq-ai/trl`, checked out at `../trl`) as a tested, released class. Those mechanics are: exact-token multi-turn episodes, a teacher context that differs from the student's, a top-k reverse-KL loss on the student's own tokens, an EMA teacher held as a second LoRA adapter, round-based on-policy training, and checkpoint/resume. The AutomationBench-specific parts stay in this repository. Those parts are: what the teacher is told (manifests, harm notes, the context engine), which turn is "wrong", which tasks are trained, and the run's stop rules.

A user can see it working in three ways:

1. The fork's CPU unit tests pass for the new trainer.
2. A tiny-model GPU smoke run of the new trainer reproduces, step for step, the loss and adapter of the payload runner on one recorded AutomationBench round.
3. The next ablation runs with the payload calling the fork trainer instead of its own loop, with round-1 metrics matching a payload-only control within stated tolerances.

This plan does not change the frozen product baseline in Milestones 0–4. Milestone 5 would add a standard `posttrain` job for self-distillation. The canonical `train.distill` contract does not cover self-distillation, so Milestone 5 needs a baseline amendment first; see Decision D5.

## Progress

- [x] (2026-12-07) Mapped the payload implementation, the TRL fork state and upstream TRL; wrote this plan.
- [x] (2026-12-07) The user approved decisions D1–D5 as proposed.
- [x] (2026-12-07) Milestone 0 merge: all 22 conflicted files resolved in `../trl-next` (`codex/carbonteq-v1.20-candidate`); not committed yet. D8 implemented: upstream `trl/generation/vllm_generation.py` plus four hooks (+37/-14 lines against upstream), new `trl/generation/carbonteq_vllm.py` (`CarbonTeqVLLMGeneration`) and `trl/generation/carbonteq_vllm_metrics.py`; GRPO and IW-OPD construct the subclass. Superseded fork changes were dropped and are listed in the fork ledger's new top entry.
- [x] (2026-12-07) Fork-only tests updated to upstream APIs: the deferred-IS and Liger-window tests were deleted (features superseded), and the float16-scoring, padding-trim and sampled-score tests were adapted to the fused LM head. 15+6 focused tests pass in a torch 2.14.1 CPU venv (`../trl-next/.venv`).
- [x] (2026-12-07) Uno dropped from the TRL layer (D9). The fork's vLLM generation tests were ported to `CarbonTeqVLLMGeneration` (23 pass). All fork-only tests pass: 104 passed, 1 skipped (torch 2.14.1 CPU).
- [ ] Milestone 0 remaining: full GRPO/RLOO/IW-OPD/SDPO/DPO CPU suites (running); decide the base (upstream main versus a `v1.20.0` tag, see the fork ledger) and the version; commit the merge locally; GPU smoke test with Qwen3.5-0.8B on the 8 GB card (colocated async LoRA sync, sleep and wake); point the `vllm` extra at the new vLLM fork release; Posttrain consumer changes (`datasets>=4.7`, `trl.trainer.async_grpo_trainer` imports, `router_aux_loss_coef` default).
- [x] (2026-12-07) Milestone 0 released by the release session as `carbonteq-v1.20.0.dev1` (`6acc3e16`, branch `codex/carbonteq-v1.20-candidate`).
- [x] (2026-12-08) Milestone 1: `trl/experimental/sdpo/multiturn_types.py` and `multiturn_render.py` in the fork (worktree `/home/hammad/projects/trl-sdpo`, branch `codex/carbonteq-v1.20-sdpo`); 22 CPU render tests. Parity script against payload-v2: 0 differences on 1,376 cases from the two recorded rounds of `smoke4-0.8b/ablation-14` (D10 cases set aside).
- [x] (2026-12-08) Milestone 2: `multiturn_loss.py` (`episode_loss`, `decision_term`, `UpdateKernels`, `ema_update`); 11 CPU tests, loss and gradients within 1e-6 of a full-logit reference. GPU: per-episode loss and importance ratios bit-identical to the payload's `episode_loss` on Qwen3.5-0.8B bf16; gradients differ by at most the payload's own run-to-run noise (e.g. 1.69e-3 vs 1.78e-3 payload-vs-payload on a 0.137 max).
- [x] (2026-12-08) Milestone 3: `multiturn_trainer.py` (`MultiTurnSDPOTrainer`, `RoundResult`, `save_adapter`), `trl/generation/lora_hot_swap.py` (`LoRAHotSwap`, `LoRARolloutEngine`); bit-exact checkpoint resume on CPU. GPU: two rounds (4 episodes each, one step per round, EMA 0.01, lr 2e-5) against the payload's `train_pass`: step losses 0.0830338 / 0.153825 vs 0.0830338 / 0.153847; adapter max-abs 8.0e-5 vs 7.9e-5 payload-vs-payload. Committed `383b4f39`; ledger and version in the release commit.
- [x] (2026-12-08) Milestone 4 (offline): `payload-v5` (copy of payload-v2 without `compare/`) gains `--online-trainer fork`; 16/16 admitted episodes align identically and rounds train (tiny model, CPU). Patch: session notes `payload-v5-online-trainer-fork.patch`. The paired workstation round waits for the 0.5.0 job image (see Outcomes).
- [x] (2026-12-08) Milestone 5: baseline amendment (`02-primitives.md`, `05-apis.md`), `train.self_distill` operation, request, settings, catalog schema, TRL adapter, job definition `train/trl-self-distill@1`, catalog settings `qwen3.5-0.8b/self-distill-smoke-v1`, binding `training/qwen3.5-0.8b-trl-self-distill-lora@1`, lab job `gsm8k-qwen-self-distill-smoke`; 26 Posttrain tests; train/jobs/work/execution/catalog/CLI/lab suites 1,948 passed, 75 skipped.
- [x] (2026-12-08) GPU smoke of `train.self_distill` on the 8 GB card (Qwen3.5-0.8B, LoRA r8, vLLM 0.35 fork in the release venv, fork `ef3e0375` on `PYTHONPATH`): two rounds of 4 two-turn arithmetic episodes through the real adapter with an in-process two-turn bridge; adapter v0 then v1 hot-swapped; 8/8 episodes admitted as exact chains; 4 optimizer steps; losses 0.0290→0.0358 (round 1) and 0.0183→0.0169 (round 2); importance ratios 1.0006 and 1.0016; peak 5.2 GiB; recovery checkpoint, adapter and summary artifacts published. The lab GSM8K job reached the Verifiers harness and failed there (see Surprises).
- [x] (2026-12-08) Fork release candidate committed: `ef3e0375` ("Version 1.20.0.dev2"), on `383b4f39`, on dev1 `6acc3e16`. Wheel `trl-1.20.0.dev2-py3-none-any.whl` sha256 `0a7b6b73f0121185d939a40395150283838166805e08a8f4facb91a6216a75f4`; sdist sha256 `f1a18f28cd1a659855514d155649e825da1a25c9cff423ffdd9462e5b6af4f62` (built with mise uv 0.12.3, `SOURCE_DATE_EPOCH` of the commit; copies in the session notes `trl-1.20.0.dev2-dist/`).
- [ ] Release: tag and push `carbonteq-v1.20.0.dev2`, upload to `carbonteq-dev`, repin Posttrain (`packages/train/pyproject.toml`, `uv.lock`), `docs/tooling/trl/README.md` evidence (release session).
- [ ] Paired AutomationBench round with payload-v5 `--online-trainer fork` against `payload` on the 0.5.0 image.

## Surprises & Discoveries

- Observation: TRL already ships `trl.experimental.sdpo.SDPOTrainer`, both in our pinned fork (`1.12.0.post14`, commit `09312dd1`) and in upstream. The payload already imports its loss function.
  Evidence: `git ls-tree 09312dd1 trl/experimental/sdpo/` lists `sdpo_trainer.py`, `sdpo_config.py`, `loss_utils.py` and `teacher_sync.py`. The payload's `episode_loss` calls `trl.experimental.sdpo.loss_utils.compute_topk_self_distillation_loss` with k=20, a tail bucket and alpha=1.

- Observation: The upstream `SDPOTrainer` is single-turn and dataset-driven. Its teacher context is a reprompt with a successful sibling solution and an environment feedback string (`SuccessfulRolloutTeacherContextBuilder`). It rejects prompts that end in tool turns. It has no per-turn notes, no muted teacher thinking, no truncation at a wrong turn, no token-class masks and no rounds. So the multi-turn trainer is new code; the loss and the EMA pieces can be reused.
  Evidence: `git show upstream/main:trl/experimental/sdpo/sdpo_trainer.py`, lines 117–330. Line 134 raises "Prompts ending with assistant prefills or tool turns are not supported."

- Observation: Upstream TRL has 19 commits under `trl/experimental/sdpo` after our base `59c4a8e1`. One is a PEFT EMA correctness fix: `22a11ab9`, "Fix SDPO and SDFT PEFT EMA initialization and synchronization under ZeRO-3" (#6829). The top-k loss function itself is unchanged.
  Evidence: `git log 09312dd1..upstream/main -- trl/experimental/sdpo/loss_utils.py` is empty.

- Observation: The live job does not import the pinned TRL. It imports `1.12.0.post9` from `/workspace/trl`, a read-only mount of an older campaign directory. Only `loss_utils` and `trl.generation.async_vllm_session.AsyncVllmSession` are used, and neither changed between post9 and post14. Upstream removed `trl/generation/async_vllm_session.py`; it exists only in the fork.
  Evidence: `docker exec sd-abl-q /opt/posttrain/venv/bin/python -c "import trl; print(trl.__version__, trl.__file__)"` printed `1.12.0.post9 /workspace/trl/trl/__init__.py`.

- Observation: The payload does not save the EMA teacher or the AdamW state. Resume rebuilds the teacher by replaying the EMA over every checkpoint (`resume_teacher`, `sdpo_online.py:1376`). That only works when each round made exactly one optimizer step, and the optimizer always restarts. The library version should save both.

- Observation: The textual auto-merge combined the fork's deferred importance-sampling call with upstream's new in-loss importance sampling, which would have applied the correction twice. It also silently dropped two fork test imports.
  Evidence: `_defer_importance_sampling(inputs, per_token_logps, mask)` sat directly above upstream's `vllm_importance_sampling_ratio` block in `_compute_loss`; ruff F821 reported `SimpleNamespace` and `defaultdict` undefined in `tests/experimental/test_iw_opd_trainer.py`. Lesson: after a large merge, lint every touched file for undefined names and read every auto-merged hunk that touches a superseded feature.

- Observation: The TRL fork's own rebase procedure conflicts with the chosen base. The ledger's rebase procedure says to branch "from the intended stable tag, never from an unreleased moving branch", but the merge uses upstream main `b1e22ad6`.
  Evidence: `CARBONTEQ_FORK.md`, "Rebase procedure", step 1. Recorded as an open decision in the ledger's new entry.

- Observation: the payload's online rounds never apply the anchor or decision terms. `train_pass` calls `episode_loss(model, student, teacher)` only, so `--loss-tokens calls+anchor` in `--phase online-train` trained exactly `calls`.
  Evidence: `sdpo_classic.py::train_pass` line 199; `sdpo_online.py::phase_online` passes `runner.episode_loss`. payload-v5's fork path refuses anchored masks in the online phase rather than silently changing them.

- Observation: with `loss_tokens="calls"` the payload's free-text call-value skip never matched: `without_call_text` runs after `restrict_to_calls` has removed the `<tool_call>` opener its region scanner waits for.
  Evidence: the fork test `test_untrained_call_parameters` failed against a literal port; the render parity tool counts 192 such cases per round as deviations (D10).

- Observation: bf16 backward on the 3070 Ti is not run-to-run deterministic. Two identical payload `train_pass` runs differ by 7.9e-5 in the adapter after two AdamW steps (sign flips on near-zero gradients move a parameter by a full learning-rate step), so the Milestone 3 tolerance of 1e-5 was unattainable even for the payload against itself.
  Evidence: session notes `sdpo-parity/gpu-noise.json`.

- Observation: `posttrain.train` may not import vLLM (import-linter contract "Training is observation and serving independent"). The colocated engine therefore lives in the fork (`LoRARolloutEngine`), as the GRPO path's vLLM code already does.

- Observation: the committed `uv.lock` at `codex/release-0.5.0` (`3a7b12a2`) names a vLLM commit (`397654eb`) that `uv sync --locked` cannot fetch; the release session holds an uncommitted relock. Posttrain tests in this session ran in the release worktree's venv with this worktree's sources first on `PYTHONPATH`.

- Observation: the GSM8K Verifiers `null` harness fails in the 0.5.0 release environment before any model call: its cached uv environment's `openai` uses `httpx2`, and the caller passes an `httpx.Timeout`, so `AsyncOpenAI(...)` raises `TypeError: Invalid timeout ... got <class 'httpx.Timeout'>`. Not caused by this change; it affects every Verifiers job using that harness there.
  Evidence: `posttrain-lab gsm8k-qwen-self-distill-smoke` (release venv `codex/release-0.5.0`, environment `gsm8k-distill-train`): 4 of 4 rollouts failed with `HarnessError: harness 'null' exited 1`; the tail of the harness traceback ends in `httpx2/_config.py` line 132. Posttrain's `_native_failure_detail` keeps the first 700 characters of the message, which hides this tail; the cause was read by temporarily keeping the tail.

## Decision Log

- Decision D1 (confirmed by the user, 2026-12-07): Add a new round-based multi-turn trainer inside `trl/experimental/sdpo/` (working name `MultiTurnSDPOTrainer`, files `multiturn.py` and `multiturn_config.py`). It reuses `loss_utils.compute_topk_self_distillation_loss` and the EMA logic in `teacher_sync.py`. It does not subclass the GRPO-style `_BaseTrainer` loop.
  Rationale: The payload's unit of work is a round of externally collected multi-turn episodes, not a dataset batch that the trainer generates itself. Forcing it into `_BaseTrainer`'s generate-score-train step would mean overriding most methods. A sibling class shares the tested loss and EMA code, and the existing `SDPOTrainer` stays unchanged for upstream compatibility. Alternative considered: extend `SDPOTrainer` with a `rollout_func` hook. It is smaller to merge upstream later, but it keeps the per-step dataset loop that our rounds do not use.
  Date/Author: 2026-12-07, planning session.

- Decision D2 (superseded the same day): The first version of D2 said to develop on the `1.12.0.post14` line and cherry-pick upstream SDPO fixes. The user then directed a new fork version release instead, with no cherry-picks, carrying every fork change forward "unless the underlying lib has made things better".
  New D2: Merge upstream main `b1e22ad6` (6 Dec 2026, version `1.20.0.dev0`) into the fork line at tag `carbonteq-v1.12.0.post15` (`290c03d8`, which is post14 plus the DPO SFT-loss fix). Work on branch `codex/carbonteq-v1.20-candidate` in worktree `/home/hammad/projects/trl-next`. This is the same pattern as the fork's previous update, commit `6a5532e2` "Merge TRL 1.12.0 with retained CarbonTeq training features". Upstream main is used rather than the `v1.19.0` tag because main supports vLLM 0.35 (#8709), which matches the vLLM fork release being prepared in another session, and it already contains the SDPO fixes (#6829, #7616, #8663, #7506). The multi-turn SDPO trainer is then built on that release.
  Rationale: A release that carries the fork delta onto current upstream avoids maintaining two diverging lines. Each conflict is resolved by one rule: keep the fork's behavior unless upstream now provides the same or better behavior, and record every dropped fork change in `CARBONTEQ_FORK.md`.
  Date/Author: 2026-12-07, user direction; planning session.

- Decision D3 (confirmed by the user, 2026-12-07): The trainer consumes already-collected episodes and calls a user-supplied `sync_policy(adapter_dir)` hook after each round. It does not own the vLLM engine or the agent loop. A separate optional helper in `trl/generation/` hot-swaps a LoRA adapter on the fork's `AsyncVllmSession`: save, then `remove_lora`/`add_lora`, then `reset_prefix_cache`, then wake.
  Rationale: Rollouts come from verifiers environments through a local OpenAI-compatible endpoint with exact token chains. That is posttrain's environment boundary (canonical doc 04: "Verifiers supplies a fresh exact-token environment trajectory; packages/train validates and projects it"). Keeping the engine outside the trainer lets the same trainer later run against a vLLM server or another rollout source.
  Date/Author: 2026-12-07, planning session.

- Decision D4 (confirmed by the user, 2026-12-07): Library checkpoints save the student adapter, the EMA teacher adapter, the optimizer state, the scheduler state and the RNG state. The payload's replay-based `resume_teacher` stays in the payload only, to resume runs started before the switch.
  Rationale: Exact resume with any number of steps per round. The payload today refuses to resume otherwise.
  Date/Author: 2026-12-07, planning session.

- Decision D5 (confirmed by the user, 2026-12-07): Milestone 5, a standard posttrain job, is gated on an amendment to `docs/post-training/02-primitives.md` and `05-apis.md`. The amendment would introduce a self-distillation job kind (working name `train.self_distill`) or extend `train.distill`. Milestones 0–4 do not need it.
  Rationale: The canonical `train.distill` requires a frozen teacher `ModelVariant` scoring the exact student tokens in the same context. Self-distillation's teacher is an EMA copy of the student, and it reads a different, privileged context (feedback notes, a replaced first message, optionally muted thinking). The completion tokens are still the student's exact ids, so the "exact-token scoring" rule holds. The "frozen teacher" and "same seats" rules do not. AGENTS.md requires a narrow amendment before such code lands in `packages/train`.
  Date/Author: 2026-12-07, planning session.

- Decision D6: The optional GRPO clipped-surrogate term (`--online-grpo-*`, `pg_chunk`) and its AutomationBench reward (`episode_reward`) are not ported. The anchor KL to a frozen start adapter (`calls+anchor`) and the decision-token Bernoulli KL are ported as optional generic terms.
  Rationale: The user directed on 2026-12-05 that new arms use self-distillation techniques only, with no SFT and no RL/GRPO. The anchor and decision terms are distillation-side regularizers with no task semantics.
  Date/Author: 2026-12-07, planning session.

- Decision D7: Forked assessment scoring (`install_fork_scoring`, a monkeypatch of `verifiers.v1.task.Task.score_assessments`) does not go into TRL. It belongs in the CarbonTeq verifiers fork as an opt-in scoring executor, under a separate plan.
  Rationale: It is environment-scoring infrastructure, unrelated to the trainer. Canonical doc 04 keeps train, eval and environment ownership separate.
  Date/Author: 2026-12-07, planning session.

- Decision D8 (chosen by the user, 2026-12-07): Carry the fork's asynchronous generation path into the new TRL release as a slim layer on upstream code, not as the current ~1000-line rewrite of `trl/generation/vllm_generation.py`, and not by moving to upstream `AsyncGRPOTrainer`. Concretely:
  - `trl/generation/async_vllm_session.py` stays a self-contained fork module.
  - Colocated `request_mode="async"` (an in-process vLLM `AsyncLLM`, built by `create_async_session`), native LoRA sync (`add_lora`/`remove_lora` plus a prefix-cache reset, working with a quantized base), and full-weight IPC sync with a version check are re-applied as a narrow addition to upstream's `VLLMGeneration`.
  - `rollout_func(prompts, trainer, inputs=...)` and group-atomic admission (`trl/trainer/rollout_admission.py`) are re-added to `GRPOTrainer`.
  - The fork delta to `trl/experimental/async_grpo/` is dropped. Only posttrain tests used it, through `RolloutSample`.
  - From upstream we adopt the LoRA-rank checks for vLLM sync and the per-model-version prefix-cache salting.
  Rationale: Upstream `AsyncGRPOTrainer` (stable since #8288) is server-only. Its documentation says "There is no colocate mode", and the vLLM server must use different GPUs than the trainer. It has no reference model or KL, and it bounds staleness off-policy (`max_staleness`, default 4). Our runs share one GPU between trainer and vLLM with sleep mode, need KL and the posttrain loss stack, and record one behavior-policy version per collection. Upstream `GRPOTrainer` still generates multi-turn rollouts in lock-step batches that wait for the slowest sequence; #8768 batches only tool calls. Revisit adopting upstream if `AsyncGRPOTrainer` gains colocate with sleep and a KL or pluggable loss.
  Date/Author: 2026-12-07, user choice after a code comparison of fork `carbonteq-v1.12.0.post15` and upstream `b1e22ad6`.

- Decision D9 (user, 2026-12-07): Drop Uno speculative decoding for now. vLLM 0.35 runs only Model Runner V2; the old runner (`vllm/v1/worker/gpu_model_runner.py`) and `vllm/v1/spec_decode/llm_base_proposer.py` are deleted, and the vLLM fork's Uno proposer (fork commits `921e732c`, `4f18cc01`, `e1b009d3`) was the only part of that fork's delta bound to them. The TRL fork removes the policy-plus-Uno composite LoRA and rejects `method="uno"`. DFlash, which the current Qwen3.5 runs use, is native in Model Runner V2. The remaining vLLM-fork delta (SM120 batch invariance, GDN chunk alignment, RMSNorm, hybrid prefix reuse, session eviction, LFM2 DSpark) re-applies at kernel or engine-core level; that port belongs to the session preparing the vLLM release (findings in the shared notes file `vllm-v035-engine-port-findings.md`). posttrain's Uno admission paths (job compilation) are a follow-up.
  Date/Author: 2026-12-07, user choice.

- Decision D10 (2026-12-08): the free-text tool-call parameter skip is computed on all assistant tokens in the fork, not on the masked sequence. Under every mask except `calls`, `calls+anchor` and `calls+anchor+decision` the result is identical to the payload; under those three the payload's skip was a no-op (see Surprises). Parity scripts set those cases aside.
  Date/Author: 2026-12-08, implementation session.

- Decision D11 (2026-12-08): Milestone 5 adds a new job kind `train.self_distill` instead of extending `train.distill`. D5 allowed either. `train.distill`'s request requires a distinct frozen teacher `ModelVariant` with its own teacher-scoring binding and identical tokenizer fingerprints; self-distillation has neither, and loosening those validators would weaken the existing contract. The new kind reuses the Verifiers bridge, the TRL policy generator and the result/finish path.
  Date/Author: 2026-12-08, implementation session.

- Decision D12 (2026-12-08): the teacher context is a settings field naming a provider: `none`, `outcome` (built in: verified outcome plus a successful sibling's final answer, SDPO's reprompt generalized to multi-turn), or `package.module:callable` (project code such as the AutomationBench context engine). Providers return a backend-neutral `TeacherView`; the TRL adapter maps it to the fork's `TeacherContext`. Rationale: what the teacher is told is environment or project policy (canonical 04); a callable keeps it out of `posttrain.train` and the fork without a new seat type.
  Date/Author: 2026-12-08, implementation session.

- Decision D13 (2026-12-08): exact token chains in Posttrain are rebuilt from the flattened `EnvironmentRollout` (prompt, completion, `env_mask`, sampling log-probabilities) plus a `TurnRecorder` that records each generator turn's new messages keyed by the exact token prefix. No re-tokenization; a rollout whose first prompt was not recorded is excluded (`first_prompt_not_recorded`). Notes for a context segment whose messages were not recorded fall back to its exact tokens.
  Date/Author: 2026-12-08, implementation session.

- Decision D14 (2026-12-08): on-policy distillation from a separate frozen teacher model stays `train.distill` (IW-OPD over Verifiers, unchanged). The fork trainer also supports a frozen adapter teacher of the same base (`teacher_update_rate=0` with `teacher_adapter=`), which is what `train.self_distill` with `teacher: start` uses; distilling from a different adapter of the same base through `train.self_distill` is not exposed as a seat yet.
- Decision D15 (2026-12-08, user-approved via the starting session): the framework base catalog holds no AutomationBench-specific selections. `qwen3.5/self-distill-crsd-v1` moved unchanged to `automationbench-posttrain/.posttrain/catalog/self-distill-crsd.yaml` (commit `fdf06eb` there; not yet listed in that project's `layer.yaml` until its `crsd_view` provider exists). The base catalog keeps `qwen3.5-0.8b/self-distill-smoke-v1` and the generic `teacher_context` options `none`, `outcome` and a project `module:function`; the test uses a neutral placeholder id.
- Decision D16 (2026-12-09, requested by the user through the AutomationBench project session): project teacher-context providers need the environment's own evidence, not only the token chain. `SelfDistillationEpisode.native_trace` now carries the rollout's unchanged native `TraceObservation` (for Verifiers, the terminal trace record), `ChainSegment.text` carries each action's decoded text (special tokens skipped, as the payload's `raw`; the AutomationBench engine reads it to decide what the attempt already wrote), and `SelfDistillationSettings.untrained_call_parameters` exposes the fork's existing free-text call-value exclusion. Both are additive with empty defaults; 02/05 record them. The AutomationBench CRSD provider (`automationbench_posttrain.teacher:crsd_view`, in the automationbench-posttrain project) is the first consumer.
  Date/Author: 2026-12-08, implementation session.

## Outcomes & Retrospective

(2026-12-08) The generic SDPO mechanics now live in the fork as `trl.experimental.sdpo.MultiTurnSDPOTrainer` with CPU tests and GPU parity at the payload's own noise floor. Posttrain exposes them as the `train.self_distill` job kind with a standard settings selection and a lab smoke job. Remaining: the release session publishes `1.20.0.dev2` and repins; the AutomationBench project (or the cleanup session's new project) adopts payload-v5's `--online-trainer fork` and implements its CRSD teacher-context provider (`automationbench_posttrain.teacher:crsd_view`, named by `qwen3.5/self-distill-crsd-v1`, which now lives in `automationbench-posttrain/.posttrain/catalog/self-distill-crsd.yaml`); a paired workstation round compares the two trainers on the 0.5.0 image.

## Context and Orientation

The terms below are used throughout this plan.

*Self-distillation* means training a model toward its own predictions under a better-informed context. The student generates an episode. A *teacher*, built from the same model weights, re-reads the same episode with extra information it would not have at test time, called *privileged context*. Examples are the task's outcome, notes on what went wrong at a turn, or the student's thinking hidden. The student is then trained so that, in its own original context, its next-token distribution moves toward the teacher's distribution at the same positions. *SDPO* is the published name of this method ("Self-Distillation Policy Optimization"). *CRSD* is this project's recipe name for one configuration of it; no code is named CRSD.

*EMA teacher*: the teacher's LoRA weights are an exponential moving average of the student's. After every optimizer step, `teacher = teacher + rate * (student - teacher)`, with a rate of 0.01 in the runs. With rate 0 the teacher stays the start adapter (a frozen teacher).

*Top-k reverse KL with a tail bucket*: at each trained position, take the student's 20 most likely tokens. Add one "everything else" bucket on each side. Compute the divergence between the student's and the teacher's distributions over those 21 outcomes. Alpha=1 makes it the reverse KL, KL(student‖teacher). The implementation already exists as `trl/experimental/sdpo/loss_utils.py::compute_topk_self_distillation_loss`.

*Token chain*: the exact sequence of token ids of a multi-turn episode, split into segments. *Action* segments are what the student generated in one turn; they carry their sampling log-probabilities. *Context* segments are the prompt, tool results and other inserted messages, as rendered by the chat template. The payload's local OpenAI-compatible endpoint records chains while rollouts run, so the trainer never re-tokenizes generated text.

*Round*: collect one episode per task attempt with the current student, build teacher contexts, run one or more optimizer steps over those episodes, save the adapter, and load it into vLLM for the next round.

Today's implementation lives in `.posttrain/state/automationbench-muted-grpo/payload-v2/runner/scripts/qualification/`. That directory is ignored machine-local state, not tracked code. The orchestration is `sdpo_online.py::phase_online`. The model setup, sequence building and loss are in `sdpo_ab_runner.py`:

- `Runtime.start`, around line 1405, loads `AutoModelForImageTextToText` in bf16 with SDPA attention, wraps it in PEFT LoRA (`target_modules="all-linear"`, excluding the vision tower), and loads the teacher as a second adapter named `sdpo_teacher`.
- `student_sequence` (line 622) and `teacher_sequence` (line 641) build the two aligned token sequences.
- The masks are built at lines 746–800 and selected in `prepare_sequences` (line 898).
- `episode_loss` (line 1198) and `chunk_loss` (line 1105) compute the loss.

The optimizer loop is `sdpo_classic.py::train_pass`: AdamW with weight decay 0.01, gradient accumulation over `--classic-batch` episodes, gradient-norm clip 1.0, and skip on OOM. vLLM runs in-process (`AsyncLLM`) with LoRA, sleep mode and optional DFlash speculative decoding, through the fork's `trl.generation.async_vllm_session.AsyncVllmSession`.

`teacher_sequence` aligns the two sequences as follows. It copies the student's chain and makes three kinds of change:

- It replaces the first user message with the context's `first_message`, plus any turn-1 note.
- For each later turn t that has a note, it appends the note to the last tool result before turn t, or adds it as a separate user message when `note_role == "user"`.
- In `muted` thinking mode, it replaces each action's reasoning with an empty thought. Those positions get no teacher prediction (`None`), so only post-`</think>` tokens can be trained.

The student's action tokens appear unchanged in both sequences. For every trained target token there is a student position and a teacher position, and the loss compares the two distributions at those positions.

Generic, and moving to TRL:

- The token-chain data model and the student and teacher sequence rendering.
- Note insertion and copy or muted thinking.
- Token-class masks: `tail`, `reasoning+calls`, `calls`, `all`, decision token, stop-decision-only.
- Truncation at a given turn, with optional extra weighted turns. The payload calls these "failure points"; the TRL code receives only turn numbers and weights.
- The chunked lm_head loss with checkpointing, and the clamped importance ratio `exp(logp_now − logp_rollout)` capped at 2.
- Per-episode loss normalization, the anchor and decision-token terms, the multi-adapter EMA teacher.
- The optimizer pass, selective per-layer compile and checkpointing for long episodes, the memory-release check, and checkpoint and resume.

AutomationBench-specific, and staying in this repository:

- Everything that decides the content of teacher contexts: `build_contexts`, the ~65 `DESIGNS`, the context engine `EngineContext` (vendored as `abce_vendor`), `first_wrong_turn` and `point_turn`, `cut_feedback`, `tool_error_text`, and harm and manifest notes.
- Task selection and rosters, the stop monitors (`monitor`, `infra_check`), evaluation collections, and run provenance.
- The verifiers `run_eval` wiring and the forked scoring.

The TRL fork lives at `/home/hammad/projects/trl`. Its remotes are `origin` (`git@github.com:carbonteq-ai/trl.git`) and `upstream` (`git@github.com:huggingface/trl.git`). The fork ledger is `CARBONTEQ_FORK.md` at its root, and the consumer page is `docs/tooling/trl/README.md` here. Fork rules are in `docs/tooling/forks.md`. Every behavioral change gets a ledger entry naming source and test files. The fork is committed, released and published manually, and only then pinned here. This session's standing rule is to commit locally and never push without the user's approval, so the release steps are listed but wait for that approval.

## Plan of Work

### Milestone 0: new fork release base (merge upstream main)

In `/home/hammad/projects/trl`, the worktree `../trl-next` holds branch `codex/carbonteq-v1.20-candidate`, created from tag `carbonteq-v1.12.0.post15`. Upstream main `b1e22ad6` is merged into it with `git merge --no-ff --no-commit b1e22ad6` and `rerere` enabled. The merge produced 22 conflicted files, about 75 hunks plus five modify/delete conflicts. The modify/delete conflicts come from upstream promoting `AsyncGRPOTrainer` from `trl/experimental/async_grpo/` to `trl/trainer/async_grpo_trainer.py` (#8288); upstream left a compatibility package at the old path.

Resolution rule per hunk: keep the fork change unless upstream now does the same thing as well or better. Every superseded fork change is listed in `CARBONTEQ_FORK.md` with the upstream commit that replaced it.

Before resolving `trl/trainer/grpo_trainer.py`, `trl/generation/vllm_generation.py`, the async GRPO and async distillation files and their tests, decide how the fork's asynchronous generation path is carried forward. The fork made async vLLM generation (`trl/generation/async_vllm_session.py`, continuous-batched colocated rollouts) the normal GRPO path, because upstream's batched generate loop blocked multi-turn RL. Upstream now ships a stable `AsyncGRPOTrainer`. The comparison and the decision go in the Decision Log as D8.

Then:

1. Update the vLLM extra to the new CarbonTeq vLLM fork release commit once it exists. Until then it stays at `f09e4479`.
2. Add the ledger entry.
3. Run the fork's tests.
4. Record the consumer-visible changes. posttrain must raise `datasets` to `>=4.7`. `router_aux_loss_coef` now defaults to the model config's coefficient. posttrain's imports from `trl.experimental.async_grpo.*` either keep working through compatibility shims or move.

Acceptance:

- The merge commits with no conflict markers.
- `python -m pytest tests/test_grpo_trainer.py tests/experimental/test_sdpo_trainer.py tests/experimental/test_iw_opd_trainer.py tests/test_async_vllm_session.py -q` passes on CPU, in an environment with torch 2.14 and the upstream-required transformers.
- The fork-only test files (`tests/test_dapo_dynamic_sampling.py`, `tests/test_rollout_admission.py`, `tests/test_grpo_peft_reference.py` and the others listed in the ledger) pass.

### Milestone 1: episode types and sequence rendering

Create `trl/experimental/sdpo/multiturn_types.py` with plain dataclasses:

- `ChainSegment`: `kind` ("action" or "context"), `token_ids`, `logprobs` for actions only, and `messages` (the chat messages the segment rendered, needed to re-render a context segment with a note).
- `TokenChain`: the segments, the first messages, and the tools schema.
- `TeacherContext`: `first_message: str | None`, `notes: dict[int, str]` (turn → text), `note_role: Literal["tool", "user"]`, `thinking: Literal["copy", "muted"]`, `last_turn: int | None` (truncate after this turn), and `extra_turns: dict[int, float]` (later turns trained at a given weight).
- `AlignedEpisode`: student ids, teacher ids, student positions, teacher positions (with `None`), target ids, rollout log-probs, turn index per target, and the selected-token mask and weights.

Create `trl/experimental/sdpo/multiturn_render.py`, porting `student_sequence`, `teacher_sequence`, `render_delta`, `first_prompt`, the mask builders and `truncate`/`truncate_with_failure_points`. Replace the payload's dict access with these types. Names that refer to AutomationBench (`receipt_notes`, failure point) become generic notes and `extra_turns`. The `</think>` token comes from the tokenizer through a `think_close_token` config field. The default is Qwen3.5's `</think>`.

Port the payload's sequence tests if any exist. Add new tests in `tests/experimental/test_multiturn_sdpo_render.py` that use a tiny Qwen-style tokenizer fixture with a chat template:

- (a) With no context changes, the teacher sequence equals the student sequence token for token.
- (b) A turn-2 note changes only the context segment before turn 2, and every target token stays aligned.
- (c) In muted mode, every reasoning position is `None` and the tail positions are aligned.
- (d) Each mask selects exactly the documented token classes on a hand-built chain.

Acceptance: the tests pass. Feed one recorded chain from a real run (Concrete Steps shows how to extract one) through the payload's `teacher_sequence` and through the new code. Both produce identical `ids`, `positions` and `targets`.

### Milestone 2: loss and EMA teacher

Create `trl/experimental/sdpo/multiturn_loss.py`, porting `episode_loss` and `chunk_loss` behind a function with this signature:

    episode_loss(model, episode: AlignedEpisode, config) -> (loss: Tensor, stats: dict)

`model` is a PEFT model with adapters `default` and `teacher`. The function runs the teacher pass under `torch.no_grad()` with the teacher adapter active, and the student pass with `default`. It applies `lm_head` in fp32 chunks of `loss_chunk_size` positions, checkpointing each chunk. It calls `compute_topk_self_distillation_loss` (k, tail and alpha from config), multiplies each token by the detached clamped importance ratio, averages per episode, and adds the optional anchor and decision terms.

Port `configure_update_kernels` and `set_checkpointing_for` as an optional `LongEpisodeKernels` helper. Port the EMA as `ema_update(model, rate)` working on PEFT state dicts. If `teacher_sync.py` already contains equivalent PEFT EMA code after the #6829 cherry-pick, reuse it instead.

Tests in `tests/experimental/test_multiturn_sdpo_loss.py`:

- Loss and gradients on a tiny random model match a direct reference implementation within 1e-6 in fp32.
- An EMA step with rate 1 copies the student, and rate 0 leaves the teacher unchanged.
- Chunk size does not change the loss.
- The importance cap applies.

Acceptance: in addition, a parity script (see Concrete Steps) computes the payload's `episode_loss` and the new function on the same tiny model and episode. They agree within 1e-6.

### Milestone 3: round trainer and checkpoints

Create `trl/experimental/sdpo/multiturn_trainer.py` with `MultiTurnSDPOTrainer` and a `MultiTurnSDPOConfig` dataclass in `multiturn_config.py`. The config covers: lr, weight decay, episodes per step, grad clip, EMA rate, top-k, tail, alpha, importance cap, loss chunk, the mask kind, thinking mode default, anchor weight, decision weight, compile and checkpoint thresholds, and the memory-release limit.

The trainer exposes:

    trainer = MultiTurnSDPOTrainer(model, tokenizer, config, start_adapter, teacher_adapter=None)
    stats = trainer.train_round(episodes: list[tuple[TokenChain, TeacherContext]], seed: int)
    trainer.save_checkpoint(directory)   # student, teacher, optimizer, scheduler, RNG, round index
    trainer = MultiTurnSDPOTrainer.from_checkpoint(directory, model, tokenizer, config)
    trainer.release_training_memory()    # raises if more than the limit stays reserved

`train_round` renders and aligns every episode, shuffles with the seed, and runs the payload's `train_pass` logic: accumulate `episodes_per_step`, clip, step, then EMA after each step, skipping an episode on OOM and recording it. It returns per-step losses, the ratio, the token counts and the peak memory. The trainer has no vLLM dependency.

Add `trl/generation/lora_hot_swap.py` with `async def load_adapter(session: AsyncVllmSession, adapter_dir, version)`. This ports `_load_student` (save, remove, add, prefix-cache reset, wake) and is the default `sync_policy` hook.

Tests:

- A CPU tiny-model round runs end to end.
- A checkpoint, then `from_checkpoint`, then one more round equals two rounds run without interruption, bit for bit, in fp32 on CPU.

GPU acceptance on the local 8 GB card, one job at a time: use Qwen3.5-0.8B and a recorded round of at least 8 episodes. Run the payload's training step (`--phase online-train`, 1 round, from the recorded chains) and the new trainer from the same start adapter and seed. The saved student adapters agree within a max-abs difference of 1e-5 (bf16 accumulation tolerance; record the observed value), and the per-step losses agree to 4 significant digits.

### Milestone 4: the payload uses the fork trainer

In the payload copy for the next experiment (a new `payload-vN`, never the running `stage-v4`), replace the loss, the masks, the sequence building, `train_pass`, the EMA and the save/refresh logic in `sdpo_online.py::phase_online` with calls to `MultiTurnSDPOTrainer`. Keep `build_contexts`, the designs, the engine, the monitors and the collection in the payload. Each AutomationBench context becomes a `TeacherContext`: the `failure_point_turns` become `extra_turns` with their weight, and the `receipt_notes` merge into `notes` with `note_role="user"`. The job image must install the fork wheel; it must not load TRL from a mounted `/workspace/trl`.

Acceptance: run one paired round on the workstation, after the current queue, never stopping a running container. Arm A is the payload's own loop. Arm B uses the fork trainer. Both use the same start adapter, roster and seed salt. Expected: identical teacher and student sequences (hash the aligned episodes), per-step losses within 1e-3 relative, and round-1 success and reasoning-length readings within run-to-run noise.

### Milestone 5: standard posttrain job (gated on D5)

Only after the user approves the baseline amendment:

1. Amend `docs/post-training/02-primitives.md` and `05-apis.md` with the self-distillation job kind, its settings type and its seats.
2. Implement the private TRL adapter in `packages/train/src/posttrain/train/integrations/`. The teacher-context provider is a project-supplied callable, so AutomationBench content stays in the work package.
3. Wire a standard job.
4. Run `uv run lint-imports`.

Implemented as decided in D11–D13:

- `packages/train/src/posttrain/train/profiles.py::SelfDistillationSettings` (rounds = `loop.max_steps`, prompts and generations per round, teacher `ema`/`start`, `teacher_update_rate`, `teacher_context`, `teacher_thinking`, `loss_tokens`, top-k, alpha, ratio cap, chunk size) and its catalog schema `self-distillation-settings`.
- `requests.py::SelfDistillationRequest` (policy, bridge, settings, environment, LoRA/QLoRA training binding, rollout inference; single device).
- `self_distillation.py`: `ExactTokenChain`, `SelfDistillationEpisode`, `TeacherView`, `TeacherContextProvider`, the `none`/`outcome` providers, `resolve_teacher_context_provider`, `TurnRecorder`.
- `api.py::self_distill` (interruption recovery picks the newest complete `checkpoint-N` of the fork format), `verifiers_requests.py::build_verifiers_self_distillation_request`.
- `backends/trl/self_distillation.py::run_self_distillation`: per round, Verifiers episodes through `TrlPolicyGenerator` over `VllmRolloutHost` (the fork's `LoRARolloutEngine`), exact chains, teacher views, `MultiTurnSDPOTrainer.train_round`, trainer checkpoint, student hot-swap; metrics `train/self_distill/*`; traces carry `self_distill_admitted`.
- `packages/jobs`: `self_distillation_definition` (`train/trl-self-distill@1`, seats `model`, `environment`, `settings`, `training`, `rollout_inference`); job kind registered in `posttrain.work`, execution profiles (`online-rl`), CLI planning and lab qualification scenarios.
- Catalog: `qwen3.5-0.8b/self-distill-smoke-v1`, `training/qwen3.5-0.8b-trl-self-distill-lora@1`; lab job `posttrain-lab gsm8k-qwen-self-distill-smoke`.

## Concrete Steps

All commands are run from the directory shown.

Milestone 0, in `/home/hammad/projects/trl`:

    git fetch origin upstream
    git worktree add ../trl-next carbonteq-v1.12.0.post15 -b codex/carbonteq-v1.20-candidate
    cd ../trl-next
    git config rerere.enabled true
    git merge --no-ff --no-commit b1e22ad6        # then resolve hunk by hunk (rule in Milestone 0)
    git diff --name-only --diff-filter=U          # remaining conflicted files

If the merge has to start over, run `git merge --abort` in `../trl-next`. rerere replays resolutions already recorded. A scratch helper that prints and resolves conflict hunks by index (ours, theirs, both) was used during resolution. It is not part of either repository.

The test environment must match the new release: torch 2.14 (upstream vLLM 0.34+ requires it) and the transformers version upstream main requires. The consumer venv is still on torch 2.13, so create a separate test venv for the fork: `uv venv ../trl-next/.venv --python 3.13`, then `uv pip install -e '../trl-next[test,peft]'`.

To extract a recorded episode for the parity tests, run from `/home/hammad/projects/rl`. Use a finished round of a completed local or copied run, never a live output directory. The chain files are `online/round-k/chains*.jsonl.gz` beside `episodes` and `outcomes`. Copy one round into `packages/train/tests/fixtures/` only if it holds no secrets. Otherwise keep it under `.posttrain/state/` and reference it by path from a test that is skipped when the file is absent.

Parity scripts live in the payload directory or the scratchpad, never in the fork. Each imports the payload function and the new function, runs both on the same inputs, and prints the max-abs difference.

Milestones 1–3, in `/home/hammad/projects/trl-sdpo` (CPU venv of the dev1 worktree, torch 2.14.1):

    TRL_EXPERIMENTAL_SILENCE=1 PYTHONPATH=$PWD ../trl-next/.venv/bin/python -m pytest \
      tests/experimental/test_multiturn_sdpo_render.py tests/experimental/test_multiturn_sdpo_loss.py \
      tests/experimental/test_multiturn_sdpo_trainer.py tests/experimental/test_sdpo_trainer.py \
      tests/test_async_vllm_session.py -q -n 4          # 71 passed

Parity and smoke scripts live in the session notes folder `sdpo-parity/` (never in a repository):
`render_parity.py PAYLOAD_DIR CHAINS_GZ MODEL_DIR` (CPU), `gpu_parity.py` and `gpu_noise.py
PAYLOAD_DIR RUN_DIR MODEL_DIR OUT_JSON` (GPU, `USE_HUB_KERNELS=NO`, release venv with the fork on
`PYTHONPATH`), `payload_fork_check.py PAYLOAD_V5_DIR CHAINS_GZ` (CPU), `posttrain_gpu_smoke.py WORKSPACE`
(run from `apps/lab`, GPU). Recorded chains: `.posttrain/state/automationbench-muted-grpo/payload/output/smoke4-0.8b/ablation-14/online/round-{1,2}/chains.jsonl.gz`.

Milestone 5 lab smoke (needs a working Verifiers harness environment, see Surprises):

    cd apps/lab
    CUDA_VISIBLE_DEVICES=0 uv run posttrain-lab gsm8k-qwen-self-distill-smoke

Validation in `/home/hammad/projects/rl` after any consumer change:

    uv sync --all-packages --locked --python 3.13
    uv run ruff check .
    uv run pyright
    uv run lint-imports
    uv run pytest packages/train
    git diff --check

## Validation and Acceptance

The work is accepted when all of the following hold. The fork's new tests pass on CPU, and the existing SDPO tests still pass. The rendering and loss parity scripts report differences of 0 for token sequences and at most 1e-6 for the loss in fp32. The 0.8B GPU parity run matches the payload within the Milestone 3 tolerances. The paired workstation round in Milestone 4 matches. Each result is recorded in Progress with its numbers, and in `docs/tooling/trl/README.md` as qualification evidence when the fork release is pinned.

## Idempotence and Recovery

The fork work happens on a new branch in a separate worktree, so it never touches the user's checkout. To start a step over, delete the branch and worktree, or reset the branch to the tag. Cherry-picks can be aborted with `git cherry-pick --abort`.

No step in this plan stops or edits running workstation containers or the `stage-v4` payload. Milestone 4 works on a new payload copy only.

Releases and pin updates are additive. The consumer pin moves from post14 to the new post version only after publication. Reverting means restoring the previous pin and lockfile from git.

## Artifacts and Notes

Evidence from planning:

    $ git -C ../trl ls-tree --name-only 09312dd1 trl/experimental/sdpo/
    __init__.py loss_utils.py sdpo_config.py sdpo_trainer.py teacher_sync.py
    $ git -C ../trl log --oneline 09312dd1..upstream/main -- trl/experimental/sdpo/loss_utils.py
    (empty)
    $ docker exec sd-abl-q ... import trl
    1.12.0.post9 /workspace/trl/trl/__init__.py

The companion fork review is `docs/research/fork-review-sd-runs-20261207.md`. It also covers the vLLM LoRA metadata sync patch and the verifiers scoring hot spots, which are separate work.

## Interfaces and Dependencies

These must exist in the fork at the end of Milestone 3, all under `trl/experimental/sdpo/`:

    multiturn_types.py: ChainSegment, TokenChain, TeacherContext, AlignedEpisode (dataclasses)
    multiturn_render.py:
        render_student(tokenizer, chain: TokenChain) -> AlignedEpisode-part
        render_teacher(tokenizer, chain: TokenChain, context: TeacherContext, think_close_token: str) -> AlignedEpisode-part
        align(tokenizer, chain, context, mask: MaskKind, config) -> AlignedEpisode
    multiturn_loss.py:
        episode_loss(model, episode: AlignedEpisode, config) -> tuple[torch.Tensor, dict]
        ema_update(model, rate: float, student="default", teacher="teacher") -> None
    multiturn_config.py: MultiTurnSDPOConfig (dataclass)
    multiturn_trainer.py: MultiTurnSDPOTrainer with train_round, save_checkpoint, from_checkpoint, release_training_memory

and, in `trl/generation/lora_hot_swap.py`:

    async def load_adapter(session, adapter_dir: str, version: int) -> None

Dependencies are the ones the fork already has: torch, transformers, peft. vLLM is needed only for `lora_hot_swap`, imported lazily. Verifiers, posttrain, and anything AutomationBench-specific must not be imported by these modules.

On the posttrain side, the payload imports the trainer from the installed fork wheel. `packages/train` gains nothing until Milestone 5.

Revision note (2026-12-07): First version, written from a read-only review of the payload-v2 scripts, the TRL fork at `09312dd1` and upstream `b1e22ad6`.

Revision note (2026-12-07): The user approved D1–D5 as written; the Decision Log entries now read "confirmed". No implementation has started.

Revision note (2026-12-07, later): The user asked for a new fork version release instead of cherry-picks. D2 was replaced, and Milestone 0 is now the upstream-main merge. The resolutions made so far are recorded in Progress.
