# Release 0.5.0: refresh the training stack (torch 2.14, vLLM 0.35 fork, TRL 1.20 fork)

This ExecPlan is a living document. The sections `Progress`, `Surprises & Discoveries`, `Decision Log`, and
`Outcomes & Retrospective` must be kept up to date as work proceeds. It follows `docs/templates/PLAN.md`,
`AGENTS.md` and the fork rules in `docs/tooling/forks.md`; the release mechanics follow `docs/publishing.md`.

Status: **in progress.** Prepared locally; nothing is pushed or published. Every outward step (pushing a fork, a GitHub
release, index publication, dispatching a release workflow, merging to `main`) waits for the user's explicit approval.

## Purpose / Big Picture

The post-training framework's rollout and training stack is pinned to the following:

- vLLM fork `carbonteq-v0.29.1.dev4`, based on upstream `44dd18fe` from 18 September 2026;
- TRL fork `1.12.0.post14`, based on upstream `v1.12.0`;
- torch 2.13.

Since then, upstream vLLM (v0.35) has shipped:

- faster DFlash speculative decoding (draft CUDA graphs, skipped draft metadata);
- faster Qwen3.5 Gated-DeltaNet kernels (ReplaySSM decode, fused prefill, wider fused verify windows);
- correctness fixes, such as int32 offset overflows in Qwen3.5 prefill at long context.

Upstream TRL has shipped a fused LM-head log-prob kernel and in-loss importance sampling. Both are the same
improvements our forks carried, now done better upstream.

The AutomationBench self-distillation runs are bound by the vLLM engine. The fork review
(`docs/research/fork-review-sd-runs-20261207.md`) ranks a vLLM LoRA-metadata patch first; it removes a per-step GPU sync
measured at 46% of the 4B engine thread.

After this release, a user installs Posttrain 0.5.0 and runs the same jobs on a stack that has all of this:

- torch 2.14;
- a vLLM fork on upstream v0.35, carrying the LoRA patch and our SM120 batch-invariance work;
- a TRL fork on current upstream, carrying our colocated asynchronous rollout path as a slim layer.

The job image reports the new versions, and the same AutomationBench training round runs faster at equal correctness.

## Scope

In scope:

1. A vLLM fork release on upstream v0.35 (the "vLLM 0.35 fork"). It carries forward the fork delta except Uno (D9 of
   `docs/plan/sdpo-into-trl-fork.md`), and adds the LoRA CPU-metadata patch.
2. A TRL fork release on upstream main `b1e22ad6` or `v1.20.0`. The merge is already resolved in
   `/home/hammad/projects/trl-next`; see `docs/plan/sdpo-into-trl-fork.md`, Milestone 0 and D8.
3. A rebuild of the CarbonTeq `causal-conv1d` 1.7.0 wheel for torch 2.14 + cu130.
4. Posttrain consumer changes:
   - torch 2.14 everywhere;
   - new vLLM and TRL pins;
   - `datasets>=4.7`;
   - AsyncGRPO imports from `trl.trainer.async_grpo_trainer`;
   - the new `router_aux_loss_coef` default;
   - removal of Uno admission;
   - the `logits_chunk_size` and deferred-IS options becoming no-ops.
5. Runtime images rebuilt against the new constraint lock.
6. Pin the Verifiers fork to the commit the job image actually installs (`bc70a7de` or its release-asset commit
   `2e4355d3`), not the stale `cf2ec7fa` in pyproject.
7. The 39 commits on `origin/main` since `v0.4.15`. They ship with this release, because it is cut from `main`.

Out of scope: the multi-turn SDPO trainer port (Milestones 1–5 of `docs/plan/sdpo-into-trl-fork.md`), which builds on
this release, and the Verifiers and AutomationBench upstream rebases.

This release does not change the frozen product baseline (`docs/post-training/01`–`06`).

## Progress

- [x] (2026-12-07) The TRL candidate merge is resolved in `/home/hammad/projects/trl-next`
  (`codex/carbonteq-v1.20-candidate`). Committed locally as merge `7b688d76` (not pushed). Fork-only tests pass: 104 passed, 1 skipped, torch 2.14.1 CPU.
- [x] (2026-12-07) The vLLM v0.35 port is mapped. Model Runner V1 is removed, and only Uno depended on it; Uno is
  dropped. Findings are in the shared notes file `vllm-v035-engine-port-findings.md`.
- [x] (2026-12-07) The LoRA CPU-metadata patch exists on the dev4 base. vLLM branch `codex/lora-cpu-metadata`, commit
  `485405f3`, was tested by the AutomationBench session.
- [x] (2026-12-07) Full TRL CPU suites (GRPO, RLOO, DPO, IW-OPD, SDPO, vLLM client/server, vLLM generation) ran on the
  candidate: 533 passed, 184 skipped, 4 failed. All four were merge slips, now fixed: a test stub lost in the IW-OPD
  merge; a monkeypatch target renamed to `CarbonTeqVLLMGeneration`; entropy detached again when the entropy bonus is
  off (the fork's contract, which upstream's test no longer checks); and the upstream tool-server test opted out of
  the fork's parity probe, because its fake vLLM cannot score it. Rerun of the fixed tests plus the IW-OPD suite:
  71 passed.
- [x] (2026-12-07) The peer session's vLLM fix `ab4a8337` (removed `mamba_cache_mode` check) is on the vLLM branch.
- [x] (2026-12-07) vLLM fork delta replayed onto `v0.35.0rc2` in `/home/hammad/projects/vllm-next` (branch
  `codex/carbonteq-v0.35-candidate`, local commits only). It has six commits:
  - version-from-tags;
  - SM120 batch-invariant GEMM rule;
  - Qwen3.5 GDN batch invariance, reworked for v0.35's ReplaySSM decode: mixed steps reuse ReplaySSM when it is on,
    otherwise the packed decode kernel, and the forced packed path now applies only when packed decode is enabled;
  - GDN prefill chunk alignment in the scheduler;
  - invariant CUDA RMSNorm;
  - LoRA host-side kernel metadata (`485405f3`). On v0.35 it no longer carries Uno's metadata banks, and its host path
    copies the token mapping before the no-LoRA exit, as upstream #66486 requires.
- [x] Superseded and skipped:
  - multi-turn prefix reuse (`28705a52`), replaced by upstream #67053, which caches the latest decode-crossed Mamba state
    on free;
  - Uno (D9).
- [x] (2026-12-07) The user chose to port the four deferred vLLM features before release. Each is now a local commit on
  `codex/carbonteq-v0.35-candidate`:
  - session-aware prefix eviction (`36762530`, test fix `1e669c95`);
  - LFM2 DSpark (`eadb33b6`), with its draft mapping moved to `SpeculativeConfig.hf_config_override`;
  - batch-invariant split-KV Triton attention (`150f1399`), reimplemented on v0.35's restructured kernel;
  - the SM120 FA4 backend (`9176044a`), with its kernel package widened to cutlass-dsl 4.8 in
    `../sm120-paged-attention` (branch `codex/cutlass-dsl-4.8`, `001378ec`, version 0.1.1, local).

  The DFlash trailing-block fix and the fork's K2 SM120 matmul table are superseded upstream (#54163/#66234 and
  #57456). The fp32 small-M matmul tile was ported separately (`fb55ab2d`).
- [x] (2026-12-07) Local vLLM v0.35 test environment: `../vllm-next/.venv`, upstream precompiled binaries for
  `c1652017`, torch 2.14.0+cu130. Focused suites pass on the RTX 3070 Ti (see the fork ledger). Two rebase slips fixed:
  - Olmo hybrid GDN inherited the Qwen GDN "validated" flag (`4f0ed9dd`);
  - v0.35's fused `gdn_prefill_conv` broke Qwen3.5 batch invariance in mixed prefill+decode steps (`a4525fde`).

  The Qwen3.5-0.8B end-to-end invariance smoke is now bit-exact. Ledger rewritten (`b0526651`).
- [x] (2026-12-07) Backported upstream `e634a0db` (ReplaySSM fp32 precision) as `c8aa60d1`; it lands after rc2 and
  drops on re-target. ReplaySSM is opt-in and does not support speculative decoding, so DFlash runs cannot use it.
- [x] (2026-12-07) SM120 suites on the workstation (RTX PRO 6000, venv `~/vllm-v035` built from `c8aa60d1` source on
  upstream `c1652017` binaries; logs in `~/sm120-qual/`):
  - Triton unified attention 1656 passed; split-KV segment invariance 34 passed; BI matmul 45 passed; LoRA shrink BI
    18 passed (`--noconftest`); SM120 FA4 unit 4 passed.
  - Mamba/GDN 1404 passed, 7 failed: 3 Mamba2 SSD chunk-scan configs exceed SM120's 101 KB shared memory (upstream,
    Mamba2-only) and 4 FlashInfer JIT cases need `nvcc` (absent in the bare venv). None touches Qwen3.5.
  - Determinism 23 passed; the 3 online tests failed only because `vllm` was not on PATH.
- [x] (2026-12-07) SM120 FA4 failed at engine start on v0.35 (`get_supported_kernel_block_sizes` now takes the KV
  spec); fixed in `29a4d7bc`. It then crashes with an illegal memory access inside the CUTLASS kernel; see below.
- [x] (2026-12-07) Real-prompt invariance test (24 AutomationBench episodes from ablation 28 round 8, 4.3k–10.6k
  tokens, the checkpoint-8 r16 adapter, DFlash 7, prefix caching, production sampling). It found that v0.35's NVIDIA
  Qwen3.5 model normalizes with FlashInfer's Gemma RMSNorm, which is not batch invariant; fixed in `619a7b40`.
  Results on Qwen3.5-4B, SM120, Triton attention:

  | Check | Before fix | After fix |
  |---|---|---|
  | batched vs alone (no DFlash) | 19/24 | 0/24 |
  | prefix-cache hit vs cold | 16/24 | 0/24 |
  | multi-turn reuse vs cold | 1/24 | 0/24 |
  | batched vs alone (DFlash on) | 24/24 | 24/24 (dev4: 22/24) |

- [x] (2026-12-08) DFlash batched decoding made bit-exact (vLLM `442d3ca3`; ledger `ae0ce69e`). Two batch-dependent
  choices in the Qwen3.5 GDN verify step caused it:
  - a verify-only step used the fused MTP kernel with its fused gated norm, while a step that also carried a prefill
    sent the verify rows through the unfused recurrence and a separate norm;
  - the CUDA MTP op splits each value head over 1, 2 or 4 CTAs by request count, so a request alone and in a batch got
    different bits (kernel test on SM120: 1–2 of 24 requests differ; the Triton port: 0).

  Mixed steps now send verify rows through the fused MTP kernel, and batch-invariant mode uses the Triton MTP port with
  one value tile per head. New test `tests/v1/determinism/test_gdn_mtp_batch_invariant.py`. Real prompts with DFlash 7,
  the r16 LoRA and prefix caching: batched, cache-hit and multi-turn 0/24 on `SM120_FA4` and `TRITON_ATTN`. Rollout
  throughput on `SM120_FA4` with invariance: 2,445 tokens/s (2,470 before the fix, when DFlash runs were not
  invariant; 2,408 if all verify steps took the unfused Triton GDN path instead).
- [ ] FlashAttention 2 under full CUDA graphs is not batch invariant on v0.35 (0.8B: 2/24; piecewise and eager: 0/24).
  Triton attention is invariant and faster on SM120, so Posttrain should select `TRITON_ATTN` when batch invariance
  is on.
- [x] (2026-12-07) SM120 FA4 fixed for Qwen3.5 (head size 256), on top of the start-up fix:
  - `sm120-paged-attention` `a85fbcb`: the head-256 dense-stride workaround copied the whole paged KV cache on every
    call and faulted in-engine. Paged K/V is no longer copied; non-dense paged K/V matches the fp32 reference.
  - vLLM `646201be`: under batch invariance decode uses the M64N64 tile like mixed steps (decode-alone and mixed-step
    rows differed by 2.4e-4). Real prompts without DFlash: batched, cache-hit and multi-turn 0/24.
- [x] (2026-12-07) Real-prompt throughput on SM120 (Qwen3.5-4B, 96 requests = 24 real prompts × 4 samples, up to 1,024
  tokens, production sampling, real r16 LoRA served at `max_lora_rank=64`, DFlash 7 at ~4.4 tokens per verify, prefix
  caching, 64 in flight):

  | Attention | Invariant | tokens/s |
  |---|---|---|
  | FlashAttention 2 | yes | 2,277 |
  | Triton (split-KV) | yes | 2,398 |
  | SM120 FA4 | yes | 2,470 |
  | default (FlashAttention 2) | no | 2,560 |
  | SM120 FA4 | no | 2,690–2,890 |

  GPU time with invariance on (Triton): invariant GEMM 45%, GDN 17% (the DFlash verify kernel alone 13%), attention 16%
  (5 points of it the drafter's FlashAttention 2), LoRA 9%, elementwise 9% (mostly the native Gemma norm). Without
  invariance, GEMMs take 1.1 s less GPU time and elementwise 0.6 s less.
- [x] (2026-12-08) General SM120 invariant matmul (vLLM `67b22cf5`). None of Qwen3.5-4B's nine GEMM shapes was in the
  tuned table. A sweep of 139 Triton tiles over 94 shapes from 21 models (plus the DFlash drafter) on the RTX PRO 6000
  found that on SM120 every non-split-K kernel, Triton at any tile or cuBLASLt under the invariant workspace limits,
  returns the same bits (M 2–8192; M=1 cuBLAS uses a GEMV that differs). The rule is now a hybrid keyed on N and M:
  Triton tiles for decode-sized M, cuBLAS once M × N passes about 512k. Leave-one-model-out it runs GEMMs 1.16× faster
  than the old rule. Qwen3.5-4B rollouts with invariance: `SM120_FA4` 2,445 → 2,621 tokens/s (faster than the
  non-invariant default's 2,560), `TRITON_ATTN` 2,398 → 2,514; batched, cache-hit and multi-turn still 0/24 with
  DFlash and LoRA, and outputs identical to the old kernel's.
- [x] (2026-12-08) Fused batch-invariant Gemma RMSNorm (vLLM `565d5d7b`): Qwen3.5's own Triton Gemma norm, one
  program per row with the residual add fused, at a fixed warp count (the default launch switches 16→4 warps above 384
  rows, which changed 1 of 265 tail rows). 3.5–7× faster than the native norm. Rollouts with invariance:
  `SM120_FA4` 2,621 → 2,844 tokens/s, `TRITON_ATTN` 2,514 → 2,649, still 0/24 on batched, cache-hit and multi-turn.
  Invariant FA4 now matches non-invariant FA4 (2,690–2,890).
- [x] (2026-12-08) The vLLM fork's `sm120` extra pins `sm120-paged-attention` `a85fbcb` (vLLM `397654eb`).
- [x] (2026-12-08) TRL fork: version `1.20.0.dev1`, `vllm` extra on the v0.35 fork, `is_vllm_available` accepts
  0.35.x (`eafec14e`). Wheel and sdist built locally (sha256 `dd9f7ee7…`, `fec723bd…`), not published.
- [x] (2026-12-08) The torch 2.14 `causal-conv1d` wheel: reuse the AutomationBench session's build
  (`causal_conv1d-1.7.0+cu130torch2.14`, sha256 `d887d4a4…`, workstation
  `/var/lib/posttrain/qualifications/sdpo-4b-sd-ablation-20261205/cc1d-t214/dist/`), copied to
  `/home/hammad/projects/worktrees/release-0.5.0-wheels/`. Not published.
- [x] (2026-12-08) Posttrain consumer changes, commit `57c4a029` on branch `codex/release-0.5.0` (worktree
  `/home/hammad/projects/worktrees/rl-release-0.5.0`, from `origin/main` `45013509`): pins, AsyncGRPO imports and
  sample fields, Uno removal (code, advisor, gates, work packages, catalog), `logits_chunk_size` no longer forwarded,
  obsolete Liger guard dropped, `USE_HUB_KERNELS=0` in job images, advisor rules for the v0.35 fork. The Verifiers pin
  was already `bc70a7de` on main.
  Validation against a local, uncommitted source overlay (local TRL, vLLM and causal-conv1d wheels plus overrides
  `mcp==2.2.0`, `huggingface-hub>=2.6,<2.7`, `pillow>=13,<14`): ruff, format and lint-imports pass; pytest 2,840
  passed, 25 failed before fixes. After fixes the remaining failures are publication bookkeeping (release ledger, CI
  mirror URLs, runtime-image constraints, lock digest in the catalog) and the xfail below. pyright: 3 errors left in
  the veRL parity tests.
- [x] (2026-12-08) Forks outside vLLM/TRL updated for vLLM v0.35 (user: "Yes, update them"); all local, unpublished:
  - Verifiers `a534e62c` (branch `codex/mcp-2.2-vllm-v035` from `bc70a7de`, worktree
    `/home/hammad/projects/worktrees/verifiers-mcp22`): `mcp==2.2.0`, and `ServerBase._with_state` re-raises a tool's
    own exception as `ToolError` after the fork's receipt failure report, so the model keeps the error text (backport
    of upstream `6b0356e1`). v1 suite passes; two e2e harness tests fail identically on `bc70a7de` (an
    `AsyncHttpxClientWrapper._state` error in the script environment).
  - `carbonteq-renderers` `0.1.12.post1.dev4` (`8853c02d`, branch `codex/vllm-v035-logprobs`): numeric `token_id`
    log-probs (hand port of upstream `b4f4ab1`). Client tests pass.
  - `carbonteq-trackio` `0.31.5.post14.dev36` (`5ad7c283`, branch `codex/v035-deps`): `huggingface-hub<3`,
    `pillow<14`; 542 tests pass, two environmental failures as on dev35.
  - `datasets` moves to 5.2: no 4.x release allows `huggingface-hub` 2.
  - Posttrain `3a7b12a2`: pins, receipts, image profiles, the veRL backend project and the endpoint's v0.35 log-prob
    form. With all fork builds and no overrides the workspace resolves (303 packages); pytest 2,849 passed, 15 failed,
    all publication-bound (release ledger, CI mirror URLs, runtime-image constraint and veRL backend locks, the
    catalog's lock digest) or caused by the local overlay's path sources. Ruff, format and lint-imports pass; pyright
    has the 3 veRL-parity errors below.
  Decision: carry upstream fixes as marked backports rather than rebasing Verifiers and renderers, so AutomationBench
  rendering and masks stay unchanged mid-experiments; the rebases stay out of scope.
- [x] (2026-12-09) veRL parity tests (`test_verl_{olmo3,sampo,trl_settings}_parity.py`) called
  `GRPOTrainer._vllm_importance_sampling_ratio`, which TRL 1.20 inlined into its loss. Each test now computes the ratio
  with a local helper that mirrors the inlined block in `GRPOTrainer._compute_loss` (TRL `1.20.0.dev2`); the assertions
  are unchanged. They run only in the veRL image; pyright passes.
- [ ] Self-distillation payload (`sdpo_ab_runner.py`, AutomationBench session) serves r16 adapters at
  `max_lora_rank=64` unless `SDPO_MAX_LORA_RANK=16` is set; Posttrain's TRL path already rounds to the adapter rank.
- [x] (2026-12-08) Fork publication (user: "Yes, publish"). GitHub releases, all pre-release except causal-conv1d:
  - `sm120-paged-attention` `v0.1.1` (`a85fbcb9`); wheel `3a8b921c…`, sdist `8123b3eb…`.
  - vLLM `carbonteq-v0.35.0.post1` (`e7fc2e7b193c4d8d83f9d68e72ee735a28f7a862`, branch `codex/carbonteq-v0.35.0`):
    the delta rebased from `v0.35.0rc2` onto upstream `v0.35.0` (`4cc0dd4c`), which adds only three CI commits, so
    the qualified code is byte-identical. Source archive `7fd1c968…`. Images use the upstream precompiled wheel
    `wheels.vllm.ai/4cc0dd4c…/vllm-0.35.0-cp38-abi3-manylinux_2_28_x86_64.whl`, SHA-256 `c1d27131…475b`.
  - TRL `carbonteq-v1.20.0.dev1` (`6acc3e16`): `vllm` extra on `e7fc2e7b`; wheel `b4ca911c…`, sdist `26624a1d…`.
    Superseded before index publication by `1.20.0.dev2`, which adds the SDPO and distillation recipes (user:
    "do the sdpo in this release"; session `sdpo-recipes`).
  - Verifiers `carbonteq-v0.3.2.dev110` (`a534e62c`); wheel `3d35cb32…`, sdist `a9939556…`.
  - renderers `carbonteq-v0.1.12.post1.dev4` (`ce20878`, ledger-only over `8853c02d`); wheel `cdaa56b1…`
    (unchanged), sdist `a29aad15…`.
  - Trackio `carbonteq-v0.31.5.post14.dev36` (`codex/v035-deps`, ledger commit over `5ad7c283`); wheel `381305b1…`,
    sdist `a8c63f7e…`. The deployed server runs dev35, the base of dev36.
  - causal-conv1d `carbonteq-v1.7.0+cu130torch2.14`, wheel `d887d4a4…`; the build source matches upstream `cd81f04`.
- [x] (2026-12-08) TRL `carbonteq-v1.20.0.dev2` (`ef3e0375`, branch `codex/carbonteq-v1.20-sdpo`): the SDPO /
  on-policy distillation trainer from session `sdpo-recipes`; the retained wheel `0a7b6b73…` and sdist `f1a18f28…`
  match the commit tree file for file.
- [x] (2026-12-08) Verifiers `carbonteq-v0.3.2.dev111` (`b735637e`): the bundled Null/Bash chat program pins
  `openai>=2.54,<3`. Unbounded, it resolved openai 3.66 (httpx2), which rejects the program's `httpx.Timeout`, so every
  Null/Bash harness run failed before its first model call (found by `sdpo-recipes` on the GSM8K harness; upstream
  main has the same line). Wheel `ef2b9b1b…`, sdist `4862c46e…`. Posttrain must pin `b735637e`, not `a534e62c`.
- [x] `carbonteq/dev` index: Trackio, renderers, causal-conv1d (runs 48024470839, 48024478561, 48024485156) and TRL
  dev2 (run 48036368715) are dispatched but queued: GitHub lists no registered `lan-release` runner although the
  `ai-release` VM answers ping. Needs the runner re-registered or restarted (`ai-infra/scripts/configure-release-runner`).
  (2026-12-09) All four now resolve from `carbonteq/dev`: `uv lock` selects trackio dev36, renderers dev4,
  causal-conv1d `1.7.0+cu130torch2.14` and TRL dev2 from the index, with the GitHub release SHA-256 values.
- [x] Merge `claude/sdpo-recipe` (`729fbb3a`, `train.self_distill`, baseline amendment D5) and the AutomationBench
  split `claude/modest-gagarin-72ef70` (`55172027`) into `codex/release-0.5.0`, after the user approves.
  Merged as `19e65268` and `a37061a7`; `2ee24384` follows.
- [ ] TRL GPU smoke test on the 8 GB card (with dev2).
- [x] (2026-12-09) Repin to the published fork releases, worktree `/home/hammad/projects/worktrees/rl-release-0.5.0`,
  branch `codex/release-0.5.0`:
  - Verifiers `b735637e` (dev111) replaces `a534e62c` in `packages/{data,eval,train}`, the job-kind profiles, the veRL
    backend project and profile, `general_smoke.py`, the CLI test, the CI comment and `release/github-constraints.txt`.
  - vLLM `e7fc2e7b` (`carbonteq-v0.35.0.post1`) replaces `397654eb` in `packages/{serve,train}`. `Dockerfile.vllm`
    overlays the upstream `v0.35.0` binary wheel (`4cc0dd4c…`, SHA-256 `c1d27131…475b`) with runtime version
    `0.35.0.post1+precompiled`; `profiles/vllm-common.txt` pins the same version (decision below).
  - TRL `1.20.0.dev2` (`ef3e0375`, wheel `0a7b6b73…`, sdist `f1a18f28…`) in `packages/train`.
  - Release receipts take the tagged commits and published sdists: Trackio `7218afa6` (sdist `a8c63f7e…`), renderers
    `ce20878a` (sdist `a29aad15…`), causal-conv1d `d44a4a84`. `release/forks.toml` names dev36, `1.20.0.dev2`, dev4 and
    `torch2.14`; `vllm` stays `carbonteq-v0.29.1.dev4` because it is sourced from the veRL profile (decision below).
  - CI mirror URLs and `apps/release/tests/test_release.py` ledger assertions name the new releases.
  - Runtime images: the base moves to torch `2.14.0+cu130` and Triton 3.8.0; the job-kind profiles take the
    workspace versions (transformers 5.25.1, datasets 5.2.0, peft 0.22.0, accelerate 1.16.0, huggingface-hub 2.6.0,
    torchvision 0.29.2, torchaudio 2.11.1). The quantization tool moves to torch 2.14, causal-conv1d torch2.14 and
    Trackio dev36 (transformers stays `<5.15` for LLM Compressor `655b83d1`); `quantization.yaml` records its new lock
    digest `fadbbdb5…`.
  - Locks: `uv lock` (mise uv 0.12.3, `VLLM_USE_PRECOMPILED=1`), `posttrain-release lock-runtime-dependencies`,
    `posttrain-release lock-dependencies` (catalog `trl-fork@current` → `f292be05…`), the quantization `uv lock` and
    `transform.lock.txt` export, and the veRL backend `uv lock --python 3.13.12` plus `backend-constraints.txt` export
    (profile digests `d63acf0e…` and `d251e81f…`).
  - Validation (worktree root, 2026-12-09): `uv sync --all-packages --locked --python 3.13` succeeds (it installs no
    extras); with `--all-extras` it installs torch `2.14.0+cu130`, vLLM `0.35.0.post1+precompiled`, TRL `1.20.0.dev2`,
    Verifiers `0.3.2.dev111`. `uv lock --check`, ruff, `ruff format --check`, lint-imports (9 contracts kept), pyright
    (0 errors), `posttrain-release lock-runtime-dependencies --check` and `git diff --check` pass; `uv run pytest`:
    2,872 passed, 88 skipped, 0 failed. Pyright's two remaining errors were in the merged SDPO code
    (`resolve_teacher_context_provider` return type, an optional access in its test) and are fixed.
- [ ] veRL release gate: the relocked backend lock records vLLM `0.29.1.dev4+precompiled`; `release_gate.py
  --release` blocks on `dependency lock must contain vllm==0.29.1.dev4` (see the decision on the locked vLLM version).
- [ ] Runtime images built locally (`posttrain-release images plan` / `publish`). This needs approval to publish.
- [ ] Release candidate workflow and final release. This needs approval.

## Surprises & Discoveries

- Observation: vLLM v0.35 deleted Model Runner V1. Every vLLM fork change that edits
  `vllm/v1/worker/gpu_model_runner.py` or `vllm/v1/spec_decode/llm_base_proposer.py` must be re-implemented on Model
  Runner V2 (`vllm/v1/worker/gpu/`).
  Evidence: `ls vllm/v1/worker/gpu_model_runner.py` at `v0.35.0rc2` gives "No such file"; `gpu_worker._make_model_runner`
  imports `vllm.v1.worker.gpu.model_runner.GPUModelRunner`.

- Observation: upstream vLLM v0.34 and later requires torch 2.14.
  Evidence: `requirements/cuda.txt` at `v0.34.0` and `v0.35.0rc2` pins `torch==2.14.0`.

- Observation: vLLM v0.35 removed `mamba_cache_mode` (#63830). The live AutomationBench engines run with
  `mamba_cache_mode='align'`, so any Posttrain or experiment config that sets it must change.
  Evidence: `git log 44dd18fe..v0.35.0rc2` contains `9a4930a7 [Core][Mamba] Remove mamba_cache_mode (#63830)`.
  The fork's own GDN batch-invariance warning still read `cache_config.mamba_cache_mode` after the replay. The engine
  then crashed at start with AttributeError. The peer session fixed this in `../vllm-next` as ab4a8337, which drops
  that clause, and found it while building a local test image (`posttrain-job-v035test:local`, not pushed).

- Observation: transformers 5.25 and later, which vLLM 0.35 pulls in, turns on Hugging Face hub kernels by default.
  Offline jobs then fail at model load. Runtime images and offline job environments must set `USE_HUB_KERNELS=0`.
  Evidence: the peer session's v0.35 test-image build, 2026-12-07.

- Observation: The local disk is nearly full. `/` is 98% full (24 GB free; the uv cache is 32 GB).
  A CUDA vLLM v0.35 test environment and new runtime images need several GB each.
  Evidence: `df -h /` on 2026-12-07.

- Observation: synthetic and short-prompt invariance checks missed every v0.35 invariance break. Prompts under one
  576-token cache block never hit the prefix cache, and prompts under the 8,192-token step budget are never split. Long
  real prompts also magnify bf16 noise: two attention backends differed by 0.05 in logprob on the same unsplit prompt,
  so only bit-exactness, not error size, distinguishes a bug.
  Evidence: the real-prompt runs above; `realbi_*.json` in `~/sm120-qual/` on the workstation.

- Observation: the dev4 production image hangs in an offline `LLM` with prefix caching and
  `mamba_cache_mode='align'`. The engine spins in its busy loop with the GPU idle after the warm-up request.
  Evidence: py-spy dump at `vllm/v1/engine/core.py:1543`, two runs, with and without DFlash/LoRA.

- Observation: on the same 24 real prompts with DFlash, no prefix cache and no LoRA, v0.35 generated 586 tokens/s
  against dev4's 461 (+27%).

## Decision Log

- Decision: Target version `0.5.0`.
  Rationale: The release changes torch, vLLM and TRL majors underneath every job image, and drops Uno. The minor bump
  signals a stack change to users.
  Date/Author: 2026-12-07, release session (to confirm with the user before the candidate).

- Decision: This session owns all forks and Posttrain for this release.
  Rationale: The user directed, via the AutomationBench session on 2026-12-07, that this thread work independently and
  focus on the Posttrain release; that session does not take the vLLM v0.35 rebase.
  Date/Author: 2026-12-07, user.

- Decision: Base the vLLM fork on upstream `v0.35.0rc2` for development, and re-target to `v0.35.0` final before
  publication.
  Rationale: The fork procedure requires a stable tag for a release. The rc is the newest tag, and it contains every
  DFlash/GDN commit the fork review ranked, except `e634a0db`. Using git rerere keeps the re-target cheap.
  Date/Author: 2026-12-07, release session.

- Decision: Port all four deferred vLLM features (split-KV invariant attention, LFM2 DSpark, session eviction, SM120
  FA4) before 0.5.0.
  Rationale: The user answered "Port them first" to the deferral question.
  Date/Author: 2026-12-07, user.

- Decision: Under batch invariance, every Qwen3.5 GDN prefill takes the unfused conv path.
  Rationale: v0.35 fuses the prefill conv only in pure-prefill steps, so invariance broke whenever a prefill shared a
  step with decodes. Against an fp32 Transformers forward the unfused path is as close as the fused one. The cost is one
  lost kernel fusion on pure-prefill steps, in invariant mode only.
  Date/Author: 2026-12-07, release session.

- Decision: Under batch invariance, Qwen3.5's Gemma RMSNorm uses vLLM's native numerics instead of FlashInfer.
  Rationale: FlashInfer's kernel changed one row's bits with the launch's row count; the native path is invariant and
  matches `GemmaRMSNorm.forward_native` bit for bit. The cost is an unfused norm, in invariant mode only.
  Date/Author: 2026-12-07, release session.

- Decision: Fix DFlash batch invariance in the GDN verify path instead of disabling the fused MTP kernel.
  Rationale: Forcing the unfused Triton GDN path is invariant too, but slower (2,408 vs 2,445 tokens/s). The Triton MTP
  port keeps the fusion; the CUDA op's request-count split cannot be pinned without changing its C++ signature.
  Date/Author: 2026-12-08, release session.

- Decision: Replace per-model SM120 matmul tables with a general hybrid rule (Triton for small M, cuBLAS for large M).
  Rationale: A refitted Triton-only rule gained only ~2% on held-out models; the hybrid gains 16% and is valid because
  every candidate kernel returns identical bits on SM120 (measured on 94 shapes). The original decision follows.
  Rationale: The user asked for a solution that works for most models on SM120, not tuning for one model's shapes.
  Date/Author: 2026-12-08, user.

- Decision: TRL fork version `1.20.0.dev1`.
  Rationale: The base is upstream main (`1.20.0.dev0`), not a release; the vLLM fork already uses the next dev number
  for such a base (`0.29.1.dev4`), and the package is served only from CarbonTeq's index.
  Date/Author: 2026-12-08, release session.

- Decision: Accept `logits_chunk_size` in configs but stop forwarding it; leave recorded catalog revisions unchanged.
  Rationale: TRL 1.20's fused LM head ignores it and warns; catalog revisions are referenced by recorded runs.
  Date/Author: 2026-12-08, release session.

- Decision: Under batch invariance, Qwen3.5's norm runs the model's Triton Gemma kernel at a fixed warp count.
  Rationale: One fused launch, invariant by construction, 3.5–7× faster than the native norm; +8.5% rollout throughput.
  Date/Author: 2026-12-08, release session.

- Decision: Carry upstream `e634a0db` as a marked backport until the re-target to `v0.35.0` final.
  Rationale: It fixes ReplaySSM precision; ReplaySSM ships opt-in in rc2. The conflict with post-rc2 ring trackers was
  resolved by keeping rc2's ring layout.
  Date/Author: 2026-12-07, release session.

- Decision: The veRL kind keeps vLLM `carbonteq-v0.29.1.dev4` (`f09e4479`) and torch 2.13 in 0.5.0; only its
  Verifiers (`b735637e`) and renderers (dev4) move.
  Rationale: The plan scopes no veRL fork release. The veRL backend is a separate environment (veRL `0.9.0.post9`,
  torch `2.13.0+cu130`, transformers 5.14.1, causal-conv1d `+cu130torch2.13`), and veRL `8e513f3b` imports vLLM
  internals (LoRA managers, fused-MoE and quantization layers, distributed utilities) that v0.35 restructured; moving
  it needs a veRL fork release and requalification. Commit `3a7b12a2` changed only the Verifiers source in
  `verl-py313/release/pyproject.toml`, and `57c4a029` did not touch the veRL kind. Renderers dev4 also moves because
  the backend must select the control environment's renderers release (`verl-py313/release/README.md`) and dev4 still
  accepts the older `token_id:<n>` form. Consequence: `release/forks.toml`'s `vllm` entry, which is read from the veRL
  profile, still names `carbonteq-v0.29.1.dev4`; the v0.35 fork selected by `packages/{serve,train}` is not in the
  ledger until the ledger gains a separate entry for it.
  Date/Author: 2026-12-09, release session.

- Decision: Keep vLLM's locked version `0.35.0.post1+precompiled` and use it as the job-kind runtime version.
  Rationale: vLLM's `setup.py` cannot produce metadata on this host without CUDA unless `VLLM_USE_PRECOMPILED=1`, which
  appends `+precompiled`; earlier locks hand-kept the plain version. Rather than edit the lock, `Dockerfile.vllm`
  passes `VLLM_RUNTIME_VERSION="0.35.0.post1+precompiled"` and `profiles/vllm-common.txt` pins the same version, so
  the installed distribution, the profile and `uv.lock` agree. The veRL backend lock shows the same drift for its
  unchanged vLLM (`0.29.1.dev4` → `0.29.1.dev4+precompiled`) after relocking, so `release_gate.py --release` now
  reports `dependency lock must contain vllm==0.29.1.dev4` (open: either record `0.29.1.dev4+precompiled` as the veRL
  profile's `vllm` and in `release_gate.py`, or relock with the plain version, before the veRL image is released).
  Date/Author: 2026-12-09, release session.

- Decision: Move the quantization tool (transform kind) to torch 2.14.
  Rationale: The universal base image now installs torch 2.14; a transform lock on torch 2.13 would replace it inside
  the kind and needs the torch 2.13 causal-conv1d wheel. LLM Compressor `655b83d1` resolves with torch 2.14 and
  transformers 5.14.1.
  Date/Author: 2026-12-09, release session.

## Outcomes & Retrospective

Nothing released yet.

## Context and Orientation

Repositories (all checked out as siblings of this one):

- `/home/hammad/projects/vllm` is the CarbonTeq vLLM fork. Remotes: `origin` is `carbonteq-ai/vllm`, `upstream` is
  `vllm-project/vllm`. Worktrees:
  - `../vllm-lora-cpu-meta`, branch `codex/lora-cpu-metadata`: the LoRA patch on dev4;
  - `../vllm-next`, branch `codex/carbonteq-v0.35-candidate`, at `v0.35.0rc2`, clean.
- `/home/hammad/projects/trl` is the CarbonTeq TRL fork. Worktree `../trl-next`, branch
  `codex/carbonteq-v1.20-candidate`, holds the resolved merge of upstream main into `carbonteq-v1.12.0.post15`. Its
  test venv is `../trl-next/.venv` (torch 2.14.1 CPU, transformers 5.26).
- The `causal-conv1d` wheel is built by `tools/kernel-wheels/causal-conv1d` in this repository.

The release mechanics are in `docs/publishing.md`. Runtime images are rebuilt whenever
`packages/runtime-images/src/posttrain/runtime_images/containers/posttrain-job-kinds/locks/workspace.lock.txt` changes.
Build them locally with `posttrain-release images plan` and `images publish` before dispatching the candidate. Lock with
the `uv` pinned in `mise.toml` (`mise exec uv@0.12.3 -- uv lock`) and `UV_SYSTEM_CERTS=1` for `pypi.lan`.

The vLLM fork delta to carry (from `carbonteq-v0.29.1.dev4`, 17 commits over upstream `44dd18fe`), each listed with
whether it is runner-bound:

- SM120 batch-invariant GEMM rule (`ec541a1a`), short-conv/GDN batch invariance (`d9d6dac6`), batch-invariant split-KV
  Triton attention (`0e6b6db2`), GDN prefill chunk alignment (`e11f1eb5`), invariant CUDA RMSNorm (`6c092f69`).
  These are kernel-level.
- Multi-turn prefix reuse for hybrid models (`28705a52`). Engine core.
- LFM2 DSpark (`08021d06`). Config, model and spec decode. Check against Model Runner V2's `dspark` speculator.
- DFlash/DSpark trailing prefix-cache block (`263363e4`). Likely superseded by upstream #54163.
- Session-aware prefix-cache eviction (`9387f186`). Engine core and API router.
- Fork version from CarbonTeq tags (`fbbba669`).
- SM120 FA4 attention backend (`vllm/v1/attention/backends/sm120_fa4.py`, part of `e1b009d3`). Re-qualify.
- Uno (`921e732c`, `4f18cc01`, the Uno parts of `e1b009d3`). Dropped.

## Plan of Work

The order is set by dependencies:

1. vLLM, because TRL's `vllm` extra and the job images pin it.
2. The `causal-conv1d` rebuild, which is independent and can run in parallel with vLLM.
3. TRL.
4. Posttrain.
5. Images.
6. The release.

Each fork follows `docs/tooling/forks.md` steps 1–5 locally: base, upstream duplicate check, implementation and
regression tests, ledger, focused tests. Steps 6–13 (push, GitHub release, publication, consumer pin) wait for approval.

## Concrete Steps

Recorded as they are executed.

## Validation and Acceptance

The release is accepted when all of the following hold:

- Each fork's focused suites pass.
- The vLLM fork passes:
  - the LoRA sync-debug test;
  - batch-invariant output identity on a fixed replay with `VLLM_BATCH_INVARIANT=1`;
  - the DFlash acceptance check on Qwen3.5-0.8B on this machine's 8 GB GPU.
- The TRL fork's colocated asynchronous LoRA rollout runs end to end on Qwen3.5-0.8B on the 8 GB GPU, with sleep/wake
  and LoRA reload.
- The Posttrain validation ladder in `AGENTS.md` passes.
- A 0.5.0 job image runs a one-round AutomationBench self-distillation smoke test.

## Idempotence and Recovery

All fork work is on new branches in separate worktrees. Abandoning means deleting the worktree and branch. Nothing is
published until approved. The index and registry are immutable, so check every version before any upload.

## Artifacts and Notes

None yet.

## Interfaces and Dependencies

The new pins are recorded as they are fixed:

- vLLM fork commit;
- TRL fork version and commit;
- torch 2.14.x cu130 wheel URL;
- `causal-conv1d` 1.7.0+cu130torch2.14 wheel.
