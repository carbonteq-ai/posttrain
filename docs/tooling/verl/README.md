# veRL training backend

## 0.10.0.post1 (selected)

Tag `carbonteq-v0.10.0.post1` (release commit
`0ddcbdf209ec54e49ca32b0d800f508c567fba6a`, branch
`codex/verl-0.10.0-vllm035`, asset receipt `b4404da2`) is upstream veRL
release `v0.10.0` (`769b3e60`) merged into the post9 line with every CarbonTeq
delta retained, then ported to the Posttrain 0.5.0 runtime: torch
2.14.0+cu130, transformers 5.25.1 and CarbonTeq vLLM `carbonteq-v0.35.0.post1`
(`e7fc2e7b`, Model Runner V2 only). Conflicts keep upstream's code where it
supersedes ours and ours where upstream has no equivalent; the fork ledger
lists each decision. Upstream removed the V0 trainer; Posttrain only uses V1.
Wheel SHA-256
`c4fa354a3db49ad6ea44c2edbffc52117085a8a857615956b19e94498030f4a3`, sdist
SHA-256 `768829cf3c4f9f207a591f7240b82cb2d1a14fa432a84542217fe5d5b112b302`.
Published: GitHub pre-release
<https://github.com/carbonteq-ai/verl/releases/tag/carbonteq-v0.10.0.post1>.

Behavior changes that matter to Posttrain:

- veRL 0.10 turns `actor_rollout_ref.model.use_fused_kernels` on by default.
  Posttrain now pins it to `False`, keeping the unfused scoring path its
  precision profiles qualify.
- `algorithm.filter_groups.metric` defaults to `reward` upstream; Posttrain
  always sets the metric explicitly.
- FSDP QAT moved out of `FSDPEngineConfig` upstream, so the LoRA FP32-compute
  QAT guard is gone.

Validation: 2,637 fork CPU tests pass (the rest are environmental and fail
identically on pristine v0.10.0); all 334 Posttrain veRL adapter, parity and
update tests pass against the release; the packed Qwen3.5 forward GPU
regression passes on the RTX 3070 Ti and the RTX PRO 6000; a two-step
Qwen3.5-0.8B LoRA GRPO run (FSDP2, SDPA, vLLM rollout, adapter sync, step-2
checkpoint) completes on the RTX PRO 6000 with pg_loss -0.163/-0.137,
grad_norm 2.81/2.85 and actor-rollout probability correlation
0.99971/0.99956.

Published kind image `online-rl-verl-py313`
(`sha256:dab82a532cc5a37303b8a43a795ca403e3b150d4b549baabfa012bbbc9200428`):
the release gate passes with its real Docker/Bake import smoke. In-image
qualification (2026-12-09, run `b0f4db15-ac82-4c01-ae7e-def5b7a4f4e8`,
local Docker on the RTX 3070 Ti 8 GB, Posttrain `075a80d9`) completed the
bounded two-step Qwen3.5-0.8B LoRA GRPO job on GSM8K through `posttrain job
run`: vLLM 0.35 engine start, adapter weight sync, rollouts, two updates and
published summary, retention and model artifacts. Policy loss -0.113/-0.023,
grad norm 2.14/0.10, entropy 0.67/0.48, clip fraction 0/0, reward mean
0.25/0.25. The run view flags incomplete rollout-policy correction evidence
and completion truncation above the five-percent promotion guard (384-token
completions), so it qualifies the runtime, not learning. It uses
`training/qwen3.5-0.8b-verl-grpo-capsule-lora-8gb@2`: the 24 GB `@6` binding
with a 256 MB weight-sync bucket (the 2 GiB default ran out of memory) and
FSDP parameter and optimizer offload (`@1` ran out of memory in the actor
backward). The 24 GB-plus `@6` run on the RTX PRO 6000 is still open: its
first attempt failed at vLLM engine start while another job held the GPU.

## 0.9.0.post9 (previous)

Tag `carbonteq-v0.9.0.post9` (release commit
`8e513f3bf3bfccb4c413846b5eb184e0b42ea9d8`, branch
`codex/resolved-engine-worker`, asset receipt `6b3ceef7`) is post8 plus every
candidate below through `c45392d2` (scoped arithmetic, rowwise and Linear
LoRA precision controls, declared microbatches, strict determinism, V1
retained-evidence and task-runner/engine-factory extension points, LoRA export
paths, FP16 scaler persistence, half-precision logit/entropy/selected-logprob
stability). All additions are opt-in; defaults keep post8 behaviour and there
are no dependency changes. The 310 CPU regressions added since post8 pass.
Posttrain R134 qualifies native SAMPO active collection on this source: real
Ray/TransferQueue rounds with uniform-group discard, informative BF16 and FP16
two-update runs and exact checkpoint continuation (399 tensors). Wheel SHA-256
`13930e0f7699fd043beeb2ab2c0b4814499fa195611b4d08f93a798a5fd89c40`, sdist
SHA-256 `726f02c69bbbc6ad8e182cd599ff81a3df946ab02f9510a9a3a7da4abe730587`.
Published: GitHub release
<https://github.com/carbonteq-ai/verl/releases/tag/carbonteq-v0.9.0.post9> and
Posttrain run <https://github.com/carbonteq-ai/posttrain/actions/runs/36996695048>.
`release/forks.toml`, the `online-rl-verl-py313` release lock and profile, and
`_FORK_NATIVE_NAME_REVISIONS` select post9. Lab veRL bindings keep the
published post8 image until the rebuilt kind image is published.

## Scoped native arithmetic candidate

The candidate adds independent, default-off full_precision_matmul and math_sdpa
engine settings. They cover native train/eval forward, backward and checkpoint
recomputation and restore the caller's switches afterward. The first disables
TF32 and reduced half-precision GEMM accumulation; the second selects math
SDPA with full-precision intermediates. They preserve model activation dtype
and objective semantics. Cooperating native scopes serialize because switches
are process-global; unrelated concurrent PyTorch work is unsupported. Math
attention may cost substantial memory and latency. Fourteen new regressions
and46 focused native tests pass with Ruff. GPU qualification without external
global overrides, ordinary profile admission and immutable adoption remain
open. Published source is c45392d22df0c1ab2258e9c0675d3a03093094af on
origin/codex/resolved-engine-worker; consumer pins are unchanged.
The existing R98 BF16/FP16 maintained physical-budget qualification
passes all three layouts at two updates with exact saved gradients/adapters
and native/population resume, but still used external arithmetic setup.
R100 maintained BF16 on publishedc45392d2 and1589 verified files removes those
overrides and passes the same three layouts: all24 saved gradients/adapters
match exactly at both updates;172 parameters/4482 old scores restore and
continued update2 matches optimizer/scheduler/loss/counters exactly. One action
clips at update2 in each layout. FP16 counterpart is live. This remains a
retained single-rank LFM actor qualification, with ordinary driver admission,
other families, distributed and release integration still open.

The R100 FP16 counterpart now exits0: exact all24 saved gradients/adapters
across all3 layouts at both updates, scale128 without skips,172 parameters/
4482 old scores restored and exact optimizer/scheduler/scaler/loss/counters
on continuation. Framework ordinary-path wiring exposes explicit
backend_options.resolved_context_layout="dense-population" alongside the
existing one-record ragged default. Composed and effective native configs must
declare the qualified dropout-free FP32 LoRA/scoped-arithmetic profile before
model allocation. BF16 mixed precision is explicitly emitted with FP32
reductions/buffers. Native ordered pack sizes override the one-record fallback;
optimizer schedule semantics stay unchanged. Ninety-nine focused tests pass;
fresh ordinary-job GPU qualification and checkpoint continuation remain open.

## Rowwise adapter arithmetic candidate

An additional default-off lora_rowwise_compute setting requires FP32 LoRA
compute and evaluates3D adapter activations per leading batch row. At equal
context widths this keeps the small adapter GEMM shape constant across pack
sizes, with extra kernel launches. It preserves2D Linear semantics and does
not promise backbone or global-reduction invariance. R92 shared updated FP16
control has exactly matching24 adapter gradients across records1/2 and repeats,
where the previous controls retained a0.0746733% gap. Thirteen new CPU cases and
40 focused native cases pass. External R93 FP16 applies two updates per layout;
all24 saved gradients and adapter parameters match exactly at both updates,
scale128/no skips. Published rowwise source:
c334d02aa7950b46ee7544c53edb43d2b401a953 on
origin/codex/resolved-engine-worker. Maintained applied-update/recovery GPU
qualification uses1587 hashed source files. FP16 exits0: gradients and adapter
parameters match exactly across records1/2 at both applied updates, scale128/no
skips. Each layout restores172 named parameters and4482 frozen old scores;
resumed update2 reproduces gradients, adapters, optimizer, scheduler, scaler,
loss and counters exactly. BF16 counterpart also exits0, with identical saved
gradients/parameters across layouts at both updates and exact recovery of the
same boundary components. BF16 has one clipped action at update2. Ordinary admission and
consumer adoption stay open.

## Linear arithmetic controls candidate

The maintained fork adds independent, default-off lora_fp32_compute and
contiguous_linear_output_gradients engine fields. FP32 ordinary LoRA leaves
retain their parameters and checkpoint keys, use native FSDP1 separate wrapping
and disable autocast locally. It requires FP32 model initialization and original
parameters; unsupported QAT, quantized and specialized leaves reject. Contiguous
Linear cotangents preserve values and address the observed stride-sensitive
backward GEMM. Neither setting alone promises batch invariance.

Ten new CPU regressions and 37 focused native tests pass with Ruff/diff. External
shared post-update probes on source7cf68728 give BF16 gradient packing relativeL2
3.562957e-7 and FP16 7.467330e-4, with exact repeats. FP16 residual sensitivity
remains under investigation. The maintained candidate starts at9f594d6a and
is published at c62c4468635ac52e70598c1ae0c546676c203347 on
origin/codex/resolved-engine-worker. Native BF16 initialization and shared
post-update backward pass on1587 hashed staged files:24 FP32 leaves,117 hooks,
unchanged parameters, exact repeats and packing relativeL2 3.562957e-7,
matching the external prototype. FP16, applied-update/resume qualification
and immutable release adoption remain gates. Consumer
pins and ordinary admission are unchanged.

## LoRA target topology candidate

The exporter must preserve full trained module paths. Reducing Gemma's
language-only targets to q_proj/v_proj makes reload select vision/audio towers
and fail. The owning fork now retains the paths without PEFT's wrapper prefix.
A real CPU adapter regression reproduces the previous unwanted vision adapter;
the existing LFM2 export check also verifies full topology. All 18 focused
export tests pass; Ruff/diff pass. Published source
3a4812cb162a58cf8fffdd582760b2353093be61 passes actual Gemma CPU adapter reload
from the native checkpoint: 50 language targets, 100 matching tensors at export
dtype, and exact zero-adapter base logits. Informative Gemma training and resume
remain gates. Pins are unchanged.

## Gemma replicated-buffer export backport

The ordinary Gemma candidate applied two zero-credit updates and published
both checkpoints, then failed final export when the merger concatenated a
scalar buffer. We adopt the existing merged upstream fix #7610 at
ddb96db19850bf820fe0aa13e4cb71b21f285869, retaining one replicated plain tensor
and rejecting rank disagreement. Four upstream regressions pass. Published
backport source 62db2a41e048c21b69d8d98ae67da55448f88dd7 successfully exports
the retained native Gemma checkpoint on CPU. Adapter reload additionally needs
the topology repair above. Consumer pins stay unchanged.

## Declared native microbatch candidate

The engine helper accepts optional ordered micro_batch_sizes to preserve
Posttrain's execution pack boundaries, including a partial final pack.
Native backward accumulation and the single optimizer step remain unchanged.
Declared sizes validate coverage, group integrity and cross-rank counts.
Candidate base 83c35675fcfe3dc5d0be47a66f624b0e1024ff6c on
codex/resolved-engine-worker. Published source:
7cf687284ba054e836b8ce34475a3e695b3dd22b; consumer pins remain unchanged.
Fourteen native CPU regressions pass, including real two-process Gloo rank
validation. Twelve framework adapter tests pass, including objective and
parameter-update equivalence under two execution layouts. Actual GPU pack
equivalence and distributed model/runtime qualification remain gates.

## Strict native determinism candidate

The opt-in full_determinism helper now requests strict PyTorch deterministic
algorithms. Its previous warn-only mode allowed SDPA Flash Attention backward
to remain nondeterministic. An external ordinary LFM BF16 resume diagnostic
confirms exact restoration of 247 native state tensors but unequal repeated
gradients; strict mode makes three repeats identical across all 24 trainable
gradient tensors. These probes stop before optimization. One native helper CPU
regression and Ruff/diff checks pass. Candidate base:
77fe49a9de909f036aa72d8568cc957d226b1e7c in codex/resolved-engine-worker.
Published source: 8f0de2365f1041954b67f74df5a14c7ba0532755 on
origin/codex/resolved-engine-worker. The correction is not yet adopted.
Fresh BF16/FP16 full-job resume,
distributed/runtime qualification and immutable pin adoption remain gates.
See the [living engine plan](../../plan/hierarchical-policy-update-engine.md).

## V1 retained-evidence cleanup candidate

Ordinary hierarchical execution applies optimizer minibatches from retained
evidence. Later updates do not allocate TransferQueue rows. The native V1 fit
loop must skip kv_clear for an empty batch, while retaining its normal saves,
logging and committed counters. A regression executes the actual fit loop over
one allocated and one empty batch; all 15 trainer-base CPU tests pass. Published
source: 076072b92baf336c2e18e9f38bf7434e4a5f3cb7 on
origin/codex/resolved-engine-worker. Immutable pins and runtime adoption remain
unqualified.

## Native V1 recipe runner extension candidate

The resolved driver subclasses the plain TaskRunnerV1Base and retains its native
agent-loop manager construction. TaskRunnerV1 remains the default Ray actor
wrapper. This avoids subclassing an already-decorated actor or accessing Ray's
private class metadata. The candidate starts from
8ae3500d80c1ec48179d786766afe6b4931bacc0 on codex/resolved-engine-worker.
The fork regression verifies plain subclassing and default wrapper availability;
consumer tests verify initialization, fit and queue/logger cleanup on failures.
Published source: 70baba82c0b2b0a8981089ca62c5ab474efe1816 on
origin/codex/resolved-engine-worker. Native full-job GPU
qualification, versioned release, pins and runtime-image adoption remain open.

## Resolved worker engine construction candidate

The hierarchical engine uses the native TrainingWorker.create_engine extension
to select its independently checked dense sampled-score subclass before model
initialization. ActorRolloutRefWorker's existing actor_worker_cls hook chooses
that training worker; native initialization, stepping and checkpoint machinery
retain ownership. The framework rejects fused/dynamic/multiple-context execution
until separately qualified. Candidate branch codex/resolved-engine-worker starts
from acad5211619aef5ed80b25e9657262f08a436b03; published source is
cad959e97471600376203d1a1d860259d32dc64d on origin/codex/resolved-engine-worker.
Two native constructor CPU tests and six framework factory tests pass; ordinary driver/actor
wiring, GPU qualification and immutable runtime adoption are separate gates.
See the [living engine plan](../../plan/hierarchical-policy-update-engine.md).

## CPU-offload FP16 scalar ordering candidate

Published source candidate `269fde84d1769469f6b02b186170f420ec353d9e`
uses `CPUOffloadShardedGradScaler` in the FSDP engine to stage inverse
scale and overflow scalars synchronously when gradients reside on CPU. A
delayed Torch2.13 scalar-copy control previously amplified gradients by
1,048,576 at scale1024. Five finite/overflow/copy-ordering/device-only
regressions pass, and actual LFM BF16/FP16 adapter linear gradients match
independent matrix equations across two updates each. This source candidate
does not change the selected runtime pin. Distributed overflow/recovery,
production release assets and nonlinear model-gradient oracles remain gates.
See [native LFM evidence](../../research/evidence/correctness-matrix/native-lfm-results.md).

Lifecycle regression source `dc08945ddecf0693ea42bfb1bf0b11312aa2a0b4`
retains the same scaler implementation and expands validation to eight tests.
CPU/CUDA scaler save/restore after overflow matches uninterrupted AdamW
exactly; a two-rank Gloo test verifies shared skip/backoff and the next finite
update. This does not qualify native-model checkpoint recovery or multi-GPU
offload. Corrected fresh LFM step2 still succeeds on1/4 matched episodes
versus2/4 before training, so the numerical repair is not a task-quality claim.
Corrected update3 retains the expected positive policy derivative and passes
all matrix/score/optimizer checks; its four fresh episodes all truncate/fail.
The small sample strengthens the need for fresh-loop qualification, not a
general efficacy conclusion.

### Native FP16 checkpoint state

Checkpoint source candidate `d0d7804795dc1254f7309916fce69898387a2a8a`
persists the native FSDP engine's enabled FP16 scaler in per-rank extra state.
A full restore rejects missing scaler state before loading model/optimizer;
explicit model-only loading, BF16 and disabled-scaler legacy state remain
compatible. The checkpoint/cleanup/scaler slice passes34 tests. Actual
LFM1.2B FP16 LoRA-only/full-optimizer checkpoints replay the next update
exactly in the same engine and a fresh process, including parameters,
moments, scaler, scheduler and RNG. Production wheels/pins, distributed
native replay, other families and fresh-population update continuity remain
open. [Native checkpoint evidence](../../research/evidence/correctness-matrix/native-lfm-results.md).

## Native padded Qwen engine source candidate

Source `8778c5d6e2ddd847d5098a24f4dc882f11ac57b4` repairs optional
FlashAttention indexing and padded Qwen forward selection. Fifteen fork
regressions pass. The real Qwen0.8B FSDP1 engine applies two BF16 updates
and two FP16(scale1) updates; score masks/gradients and AdamW arithmetic
pass independent checks. High-scale FP16, packed/distributed paths, other
families and production release assets/pins remain open.
See [native-engine evidence](../../research/evidence/correctness-matrix/native-verl-results.md).

## Source candidate math qualification

Published source candidate `10ad6babade57546139554a67bc8469118627748`
retains the dedicated SAMPO token-credit loss and early invalid-score masking,
and extends stable k3 arithmetic through absolute delta 0.25. The finer
independent sweep passes all 3880 checks. Its loss/gradient kernels agree on
real Qwen, LFM and tiny Gemma4 BF16/FP16 model outputs; TRL applies the
updates. Native veRL engine, normalized production mapping, release assets
and immutable runtime adoption remain open.
See [matched-kernel evidence](../../research/evidence/correctness-matrix/matched-kernel-results.md).

## 0.9.0.post8

Tag `carbonteq-v0.9.0.post8` (release commit
`ef1c37715fa75de5973ae5b3c398383cd7e0093d`, branch
`codex/agent-loop-config-defaults`, asset receipt `be582879`) is post7 plus one
config fix. Since post2 the agent-loop manager read
`rollout.agent.num_cpus_per_worker`, `max_concurrent_episodes` and
`max_concurrent_episodes_per_worker` from the struct trainer config, but
`rollout.yaml` never declared them; Posttrain passes them only with
`rollout_execution` (accepted on no published fork revision), so every veRL
job failed before its first rollout with `ConfigAttributeError`. Found by the
0.4.12 qualification `q0412h-verl-qwen08b-bf16-r1`. Post8 declares them with
the dataclass defaults (1.0, null, null: one reserved Ray CPU per worker and
unbounded fan-out); the fork test
`test_default_trainer_config_declares_every_agent_loop_field` fails on post7.
Wheel SHA-256 `9da6fb77815d66aa424ab71adfed4862be5291dd12f7a15df4da81d8ffcc0d08`,
sdist SHA-256 `ea34395aea7121f45e43045161830245e4239b0dd08495c9bf2a8f3438725cb1`.
Published: GitHub release
<https://github.com/carbonteq-ai/verl/releases/tag/carbonteq-v0.9.0.post8> and
Posttrain run <https://github.com/carbonteq-ai/posttrain/actions/runs/36489415680>.
`_FORK_NATIVE_NAME_REVISIONS` records post8 and its receipt. Relocking the
`online-rl-verl-py313` kind changed only veRL.

The 0.4.13 branch (`codex/verl-vortex-active-sampling`) keeps the post8 pin
and turns on post6's additions through the VORTEX port: its adapter maps
active sampling, the adaptive curriculum, SAMPO, every TRL GRPO setting and
candidate-batch DAPO to the fork's native keys, and accepts LFM2.5 (which
needs post7's LoRA-sync fix). The Phase 4 and Phase 6 bindings in
`apps/lab/.posttrain/catalog/verl-vortex-parity.yaml` pin post8.

## 0.9.0.post7

Tag `carbonteq-v0.9.0.post7` (release commit
`6069abe14e2b3d27c89815a6502b849f15124e12`, branch `codex/vortex-lora-sync`,
asset receipt `07ecac23`) is post6 plus the LoRA weight-sync fix. veRL named
the synced LoRA tensors with the model's full HF-to-vLLM mapper, whose stacked
maps rename `q_proj`/`k_proj`/`v_proj` to `qkv_proj` and LFM2's `w1`/`w3` to
`w13`; the constituents collapsed onto one name, the last one won, and LoRA on
fused layers crashed or silently loaded the wrong weights. Post7 uses vLLM's
rename-only mapper, as vLLM's own adapter loader does. Post5 and post6 have the
bug. Wheel SHA-256
`9786ec44fbdba367791d8e9a4c58a895955639c79c4b9dd0e3a403a05b5e29c5`, sdist
SHA-256 `3b0259523476d67aff9282b2b3c775c081bd866c04d369ad7a5eda8af6607088`
(`carbonteq/dev` serves both). Published: GitHub release
<https://github.com/carbonteq-ai/verl/releases/tag/carbonteq-v0.9.0.post7> and
Posttrain run <https://github.com/carbonteq-ai/posttrain/actions/runs/36483660287>.

Post6's additions (round-based active sampling, candidate-batch DAPO, a prompt
selector, TRL-mode GRPO statistics and excluded rows, admission retries, the
`sequence_clip` loss, the rollout-correction lower clamp and log-ratio bound,
a linear LR schedule, extra SAMPO metrics) are opt-in, and 0.4.12's adapter
selects none of them. Composing veRL's Hydra config for every override set the
0.4.12 train tests generate (35 sets: GRPO with and without LoRA, DAPO group
filtering, GDPO, CAPO, OLMo 3, FP16 and BF16 training and rollouts, adapter
continuation, distillation, TurboQuant KV cache; veRL SAMPO stays rejected)
under post5 and under post7 differs only by
the new keys at their defaults (`algorithm.active_sampling.enable=false`,
`filter_groups.candidate_batches=false`, `grpo_std_epsilon=null`,
`grpo_std_scope=group`, `exclude_flagged_rows=false`,
`rollout_correction.rollout_is_clip_min=null`,
`rollout_is_log_ratio_bound=20.0` (the previous fixed bound),
`data.prompt_selector.class_path=null`,
`trainer.v1.sampler.failed_group_attempts=0`); with those defaults the trainer
takes the post5 code paths. The one runtime change is the LoRA-sync mapper.
`_FORK_NATIVE_NAME_REVISIONS` records post7 and its receipt, so GDPO and CAPO
(`token_clip`, `k3_unclipped`) are accepted on it. Post8 supersedes it in 0.4.12.

## 0.9.0.post5 and the VORTEX port (in progress)

Tag `carbonteq-v0.9.0.post5` (release commit
`9fd6e7a31396ba33a29233cc869ab05b0a9e5a80`, branch `codex/vortex`, pushed) is
post4 plus the `token_clip` policy loss (asymmetric PPO token clipping without
veRL's dual clip or log-ratio clamp) and the `k3_unclipped` KL estimator.
Retained wheel SHA-256
`c16a2ad14d1bd60947229bde41fae99955a4fcb7ab3f892020ef0c24e35dd158` (byte
reproducible), sdist SHA-256
`3c9e17c2d04a798eae1836e8dd82f64480bcbe4d8ee94441028625b2da71df57`. Published:
GitHub release
<https://github.com/carbonteq-ai/verl/releases/tag/carbonteq-v0.9.0.post5> and
Posttrain run <https://github.com/carbonteq-ai/posttrain/actions/runs/36445711207>
(`carbonteq/dev` serves both hashes). `codex/release-0.4.12` pins it for the
`online-rl-verl-py313` kind together with the framework's Verifiers `cdd2ec76`,
`carbonteq-renderers` 0.1.12.post1.dev2 and the Qwen3.5 fast-path kernels
(`fla-core`, `causal-conv1d`); the regenerated backend lock and constraints
digests are in `verl-py313/profile.toml`.

Post5 fixes a live bug: the adapter selects both names for GDPO and CAPO, and
post3/post4 register neither, so those runs failed at veRL's first actor
update. The worker now records which fork commits register each fork-only name
(`_FORK_NATIVE_NAME_REVISIONS` in `backends/verl/worker.py`) and rejects a
clean checkout at any other revision before veRL starts. A strict-xfail test
(`test_pinned_verl_fork_registers_every_native_name_posttrain_requests`) fails
as soon as the job kind pins a fork with the names, so the pin commit must
remove its marker; `test_verl_fork_native_names.py` checks the record against
an installed veRL.

With post5 the adapter maps `algorithm: olmo3` natively: `loss_agg_mode=token-mean`,
`policy_loss.loss_mode=token_clip`, clip 0.2/0.272,
`algorithm.norm_adv_by_std_in_grpo=false`, decoupled rollout correction
`rollout_is=token`, `rollout_is_threshold=2.0`, and `kl_loss_type=k3_unclipped`
for a nonzero `beta` (the LoRA reference is the base model, as in TRL). A CPU
parity test feeds one fixed batch (both clip bounds, the correction cap,
dual-clip and KL-clamp regions, a truncated rollout) through TRL post11's
`GRPOTrainer._compute_loss` and veRL's `ppo_loss`; advantages, correction
weights, loss and gradient agree to float64 round-off. `truncation_penalty` is
applied in the veRL agent loop by the same shaping function as the TRL path and
is accepted for GRPO and DAPO. OLMo 3 itself stays rejected on veRL until
active sampling is ported (plan [verl-vortex-port.md](../../plan/verl-vortex-port.md),
Phase 2).

## Round-based active sampling (post6; selected on the 0.4.13 branch)

Fork branch `codex/vortex-active-sampling` commit
`6c7295cd411c4d3973ddc206e43816560c842336` (post5 plus this delta, not
pushed) adds `algorithm.active_sampling` to the synchronous V1 trainer with
TRL post11's round semantics: round one dispatches the batch plus
`oversample` prompt groups; each later round dispatches only the missing
groups plus `oversample_refill`, capped at round one and at the remaining
pool of `max_candidate_batches * train_batch_size`; a round completes before
its groups are judged (reward spread of `seq_reward`, the shaped reward);
failed groups are rejected; the first target groups in dispatch order form
the batch. Metrics use TRL's `active_sampling/...` names and values, mapped to
the same `train/rl/active_sampling_*` names. The trainer rejects an oversampled
first round larger than the engines' `max_num_seqs`, the agent episode limit
or worker slots; the launcher and `posttrain job plan` apply the same guard.

The adapter maps `ActiveGroupSampling` for OLMo 3 and accepts OLMo 3 only on
a fork revision recorded with `active_sampling` (or a dirty candidate
checkout), so the selected post5 still rejects it. A side-by-side test against
TRL's real `_prepare_active_sampling_inputs` agrees on 19 scenarios. The 8 GB
GPU check needs a release candidate and kind image containing this commit.

## Adaptive curriculum through the prompt selector (post6; selected on the 0.4.13 branch)

Fork commit `24920b395f8571f8f5be6b9d8469737f2355dcc9` adds
`data.prompt_selector`: a selector chooses the dataset rows of every dispatch
(`initial_batch`, or each numbered `active_sampling_refill` round), observes
finished groups' `seq_reward` values in dispatch order, and saves/loads its
state in each `global_step_*` folder. Posttrain's
`PosttrainCurriculumSelector` (`backends/verl/curriculum.py`) runs the same
`AdaptiveCurriculumRuntime` as the TRL path; its events and metrics are
journaled to `verl-curriculum-events.jsonl` and replayed by the parent, and
the final state is published as `adaptive-curriculum-state`. The snapshot
`adaptive-curriculum-state.json` sits in each veRL checkpoint folder and is also
copied to `curriculum-checkpoints/step-<N>/`, which the launcher publishes as the
TRL path's per-checkpoint view (`checkpoint-<N>/curriculum`), so
`--curriculum-checkpoint-step` warm starts work from veRL runs. The
adapter accepts the curriculum with GRPO and OLMo 3 (not DAPO) on revisions
recorded with `prompt_selector`.

## TRL-equivalent GRPO settings (post6; selected on the 0.4.13 branch)

Fork commit `2607b91d3cccc9d73aae924734b5104bf8cfb590` lets veRL reproduce every
GRPO setting Posttrain selects: sampler correction in all four TRL modes with
lower and upper bounds and exact log ratios; TRL's advantage scaling (group or
batch std + 1e-4, or none) with masked truncated completions excluded as TRL's
NaN rewards are; row exclusion after advantages; TRL's group admission (retry
with the same prompt, then drop, loss normalized over real rows); and the
linear LR schedule. GRPO and DAPO on veRL now use `token_clip` and
`k3_unclipped`, so their loss matches TRL's too. This changes veRL GRPO runs:
their settings always declared these semantics, but earlier veRL runs used
dual clipping, a clamped KL, no sampler correction, veRL's 1e-6 std epsilon
and refill-with-new-prompts on failures. Two DAPO combinations
were first kept TRL-only (curriculum with DAPO, and batch advantage scaling
with DAPO dynamic sampling); fork commit
`ce8e0430018204b03c009b72bfba3b58968696c7` then added TRL's candidate-batch DAPO
dynamic sampling (`algorithm.filter_groups.candidate_batches`), so no GRPO
setting is rejected on veRL. Runs record `verl_semantics: trl-parity-v1`;
`CHANGELOG.md` lists every difference from earlier veRL runs. CPU parity: 49
tests against TRL post11's real code (plan Artifacts).

## SAMPO on veRL (post6; selected on the 0.4.13 branch)

Fork commit `4d37a18bc492f0f4f9c224285603740ef4a2ba54` adds `sequence_clip`
(TRL's `importance_sampling_level="sequence"` objective: one ratio per row with
gradient through the mean log ratio) and SAMPO hierarchy evidence metrics. The
adapter now accepts SAMPO: fork SAMPO estimator, `sequence_clip`,
`seq-mean-token-mean`, clip 0.003/0.004, `k3_unclipped` KL, token or sequence
sampler correction truncated at the selected cap, round-based active sampling,
optional curriculum and truncation penalty; the TRL-equivalent settings
above (masked truncated completions, admission retries, every correction mode
and bound) apply to SAMPO too. This replaces the historical GSPO mapping
described under "SAMPO operating configuration" below, whose runs predate the
rejection that preceded this port.

## LFM2.5 on veRL (post7; selected on the 0.4.13 branch)

LFM2.5 (hybrid short-convolution and attention blocks, tied input and output
embeddings) needs no fork source change: Transformers' `Lfm2ForCausalLM`
trains under FSDP2 with `use_remove_padding=false`, PEFT `all-linear` selects
the attention `q_proj`/`k_proj`/`v_proj`/`out_proj`, short-convolution
`in_proj`/`out_proj` and feed-forward `w1`/`w2`/`w3` projections (never the
tied `lm_head`), and the CarbonTeq vLLM's `Lfm2ForCausalLM` accepts those
LoRA names through its packed-module mapping. Fork commit `7d850ef5` adds a
CPU regression test that exports such an adapter through `verl.model_merger`
and reloads it with identical logits.

The Posttrain side was the renderer. The veRL agent loop used the default
renderer for every non-Qwen family, ignored the model's package chat template
and never recovered LFM2.5's Python call lists (`<|tool_call_start|>[...]`),
so LFM2.5 would have seen different prompts and tool calls than on TRL. The
launcher now resolves the renderer with the TRL backend's own function
(`renderer_config_spec`: family config, reasoning-mode template arguments,
package chat template, tool-call protocol) and the agent loop rebuilds it.
Bindings for LFM2.5 on veRL use no fused-kernel or Qwen-specific Hydra
overrides; `attention_implementation: sdpa` is fine. The GPU check passed on
post8 (`verl-vortex-lfm12-check-20260929-r6`, two updates of LFM2.5-1.2B on
the 8 GB card).

The Phase 6 parity runs (`docs/plan/verl-vortex-port.md`, Artifacts) ran
VORTEX and SAMPO on the RTX PRO 6000 workstation. Each veRL run had a TRL
twin, for Qwen3.5-0.8B and for LFM2.5-1.2B. Before these runs, the in-process
Verifiers client passed flat tool records, which rendered shorter prompts. It
also turned calls with non-conforming arguments into plain text. Both
differences were fixed in `5197a400`. The veRL generator now matches
Verifiers' train client, which serves TRL's turns:
- it sends the wire shapes;
- it runs the same tool calls;
- it reports the same finish reasons;
- it stops on the same stop tokens.

After the fix, first-turn prompts have identical token counts on both
backends. Update-1 rewards on the shared tasks are within two standard
errors for all four pairs. SAMPO KL and LFM2.5 gradient norms agree. The
Qwen3.5 gradient norm differs from TRL's by up to 5x in both directions.
This gap is still open.

## FP16 metrics (0.9.0.post4, contained in post5)

Branch `codex/precision-fp16` tags `carbonteq-v0.9.0.post4` at immutable
release commit `54124edfb8d0b73694696400cf07a76a14d9be65`: post3 plus
`actor/loss_scale` and `actor/optimizer_step_skipped` from the FSDP engine's
fp16 `ShardedGradScaler` and the rollout-versus-actor log-probability gap
(`training/rollout_logp_diff_{mean,p99,max}`,
`training/rollout_seq_logp_diff_abs_mean`); no training or dependency change.
Wheel SHA-256
`1e5e5a50c14ec486019421ca06de03fbbc24010f850f5e66f2d731469a8f8eb0`;
sdist SHA-256
`8620646c250e85a0dee984d360a4c102e97a4776d5711accea8eb66a743445e5`.
Post4 is published; post5, post7 and post8 contain it; post8 is the 0.4.12 selection.

## Rollout-execution development candidate

Branch `codex/verl-rollout-execution` publishes `0.9.0.post3` from immutable
release commit `18338a0efbd6f103378d2861f4a078ad243db455`. Post3 retains
the post2 behavior and pins its `vllm` extra to CarbonTeq vLLM commit
`fbbba6698b2f8a912b94705cfc09eb4fd7243716`. This dependency release does not
claim native K2 training support in veRL. Post2 added opt-in Ray agent-worker episode limits, explicit CPU
reservations, and complete failed-group replacement in the V1 TransferQueue
path. The framework accepts a private
`TrainingBinding.backend_options.rollout_execution` mapping with
`env_workers`, `episodes_per_worker`, and `worker_native_threads`; it validates
their product against the Verifiers bridge's global `max_concurrent` and maps
the values to native veRL settings. Native overrides cannot replace those
owned settings.

The candidate also has a deterministic native partial-rollout gate. It proves
that an aborted assistant generation resumes from the original prompt plus its
retained generated prefix, spends only the remaining token budget, preserves
token-aligned behavior log probabilities exactly once, and reports the served
policy span across versions. Nine native continuation tests pass; the existing
real AutomationBench bridge test separately proves one emitted tool action is
executed once before the next model turn. This is CPU protocol evidence, not a
changed-weight GPU qualification.

The candidate wheel SHA-256 is
`55db59d956084c27941a787952c1d66fcdbd4f7c1d71c9ddd1f20c283af7186f`;
the sdist SHA-256 is
`75caad0671f3f3f70241b049ff6b3fb937cee34a4bdcadd74230b1c46bc4bb31`.
Posttrain workflow `35292934219` passed development-index publication,
exact-byte readback, and clean installation. The development profile selects post3, but
runtime-image reconstruction and a real GPU collection/update gate are still
required before stable promotion. Renderer construction is now
binding-driven for Qwen and LFM, but the existing Qwen-only GPU qualification
policy remains in force.

## GDPO/CAPO follow-on implementation (unpublished)

Algorithm qualification uses deterministic synthetic turn inputs separately
from LLM-judge calibration. The qualification-only runner is
`scripts/qualification/automationbench_deterministic.py`; its fixture wheel is
installed into the isolated interpreter and its digest is retained in selection
and native evidence. Native AutomationBench success is not overwritten.
The first live attempt exposed unset `min_p` being forwarded as `None` to vLLM;
the framework adapter now omits unset options and preserves explicit zero values.
Startup telemetry now labels GDPO/CAPO correctly instead of SAMPO. These fixes
pass the 51 adapter tests; they do not yet close the five-update live-run gates.

Both deterministic veRL runs subsequently completed five updates:
`gdpo-deterministic-d` and `capo-deterministic-a`. Independent Decimal mean/min/max
advantage audits and native Episode token/mask/logprob parity pass. CAPO retained
one rejected max-turns group before replacement. These are not resume or release
certifications. Strict export reload found the merger's leaf-name target
inference could attach untrained vision layers. The unpublished fork now saves
exact module paths, with 17 merger tests passing; original exports are retained
and fresh exports are regenerated from unchanged final checkpoints. Follow
Revision 11 of the execution plan for exact evidence and remaining gates.

The native turn-reward bridge also transports complete selected turn scores into
SAMPO metadata. An explicitly selected scorer is included in its checkpoint
recovery digest; the unselected sparse-terminal path stays unchanged.
The candidate V1 trainer accepts a recovery-only structured contract without
overriding SAMPO admission policy. Framework backend/recovery/SAMPO tests:
61 passed on 2026-09-06. Live veRL turn-reward qualification remains open.

The v0.9.0 candidate checkout now contains explicit structured-reward profiles,
V1 raw evidence transport, bounded invalid-group replacement, ordinary token
clipping and unclipped k3 KL. Legacy loss profiles are unchanged. Checkpoints
retain a selected reward-contract digest and reject missing/changed identities.
The adapter maps versioned projection settings into this contract; runtime
qualification and publication of a new fork version remain open. Do not point
stable pins at this dirty source checkout or claim these changes exist in post1.

## 2026-09-06 upstream audit: candidate, not a pin update

The user subsequently prioritized the full upgrade. The retained fork is now
integrated on v0.9.0, committed and pushed as
`cec7e74c361bb973b641db8dfbb75a5544c33139`, and released as candidate
`carbonteq-v0.9.0.post1`. Its wheel SHA-256 is
`3d66ac6b78848ef591dd6e4be4d324fcac12c27247a05ad1c14dcf9fb370256e`;
sdist SHA-256 is `6da77c10e5d37399c655b15e3ed78d520be2ca648ed763d43ccb7404dfe53d72`.
Validation: 151 focused CPU source checks and 63 installed-wheel checks pass.
SAMPO/V1 transport, bounded refill, dense teacher alignment, 3-D position
repair, QLoRA and speculative metrics remain; equivalent upstream fixes replace
the old maintained deltas. Posttrain Actions `34006221953` publishes retained
bytes to dev. Stable consumer adoption remains gated on runtime-image/GPU
qualification; the harness's Ray 2.49.2 is not the runtime's Ray 2.56.1.

The selected source remains `808923d487aa2c524fda02cf5289110541b4221f`.
Upstream v0.9.0 is available at `483b8a009ba3a97563edee3a19887e4862b8094a`,
but a direct switch would lose SAMPO and its V1 identity/metadata transport.
Dense teacher alignment, repaired 3-D position IDs, bounded group refill,
LoRA synchronization/checkpoints, and distillation normalization require parity
review when porting to that stable base.

An isolated `/home/hammad/projects/verl-gdpo-capo` candidate includes the
REINFORCE++ observation-credit fix from upstream: masked tool observations no
longer erase credit for earlier actions. Twenty-eight native CPU core/regression
tests pass, including non-unit discount factors and float32/float64. This does
not change CAPO's direct-token-credit objective. The dirty `verl-upstream`
checkout is untouched; the candidate is uncommitted and unpublished, and the
runtime-image/GPU gates remain open. Its fork ledger and
`docs/plan/gdpo-capo-dual-backend-support.md` record the exact changes.

The framework exposes veRL as the general versioned training backend product
`verl@<version-or-revision>`. The public operation names and requests remain
`train.grpo` / `GRPORequest` and `train.distill` /
`OnPolicyDistillationRequest`; callers do not use veRL-specific job types.

## Trainer and rollout precision

`backend_options.training_precision: fp16` on a veRL training binding selects
veRL's own FP16 path (upstream verl-project/verl#4036 and #6150, both in the
published fork 18338a0e): the worker adds
`+actor_rollout_ref.{actor,ref}.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp32,buffer_dtype:fp32}`,
and the V1 trainer's `FSDPEngine` then computes in float16 over float32 master
weights with a `ShardedGradScaler(growth_interval=400)` that skips overflowing
steps. veRL builds that scaler in its Ray actors without a configurable start,
so for `fp16_initial_loss_scale` (default 1024) the worker also passes
`++ray_kwargs.ray_init.runtime_env.env_vars.POSTTRAIN_FP16_INITIAL_LOSS_SCALE`
and the Ray `worker_process_setup_hook`
`posttrain.train.backends.verl.loss_scale_hook.configure_initial_loss_scale`,
which makes the value the constructor's default `init_scale` in every Ray
worker. The bf16 default adds no override. The rollout `engine.dtype` becomes
`actor_rollout_ref.rollout.dtype` (default `bfloat16`; float16 for a TurboQuant
KV cache). veRL logs neither the loss scale nor skipped steps; Posttrain records
a step whose gradient norm is infinite under fp16 as
`train/optimizer_step_skipped`. veRL's rollout-versus-actor mismatch metrics are
probability differences (`train/rl/sampling_prob_delta_*`). GPU qualification
(`qwen08b_gsm8k_verl_grpo_precision_{bf16,fp16}_local.yaml`) waits for the
kind rebuild described below; see `docs/plan/fp16-training-precision.md`.

## Training settings on veRL

The veRL backend runs a selection exactly as the TRL backend would, or rejects
it at `posttrain work-package plan` and again when the launch plan is built
(`posttrain.train.backend_support`). Training loop, as of 0.4.12:

| Setting | veRL mapping |
| --- | --- |
| `lr_scheduler_type: constant` | `actor.optim.lr_scheduler_type=constant`, `lr_warmup_steps=0` (Transformers' `constant` never warms up) |
| `lr_scheduler_type: constant_with_warmup` | `constant` with `lr_warmup_steps = ceil(max_steps * warmup_ratio)`, the TRL value |
| `lr_scheduler_type: linear` (the default) | rejected: veRL 0.9.0.post4 schedules only constant (after linear warmup) and cosine |
| `seed` | `data.seed` (prompt order), `rollout.seed`, `actor.data_loader_seed`, `actor/ref.fsdp_config.seed` |
| `logging_steps` | must be 1; veRL logs every update |
| `per_device_batch_size` x `gradient_accumulation_steps` | must equal prompt groups x generations; one optimizer step per update (`ppo_mini_batch_size` = prompt groups) in micro-batches of `per_device_batch_size` rows per device (`ppo_micro_batch_size_per_gpu` and the log-prob micro-batches); the rows must split evenly over the devices |

Weight decay is 0.0, the Transformers default the TRL backend trains with
(veRL's own default is 0.01). Before 0.4.12 veRL ignored the schedule, seed,
logging cadence and batch split: it always ran a constant rate, micro-batches
of one row, weight decay 0.01 and an unseeded prompt order, while the lab veRL
settings left the schedule at the `linear` default. Those settings now state
`lr_scheduler_type: constant`, what they ran.

GRPO settings veRL does not receive are rejected unless left at their
defaults: `adaptive_curriculum`, `active_sampling`, `advantage_scaling`
(`group`), `importance_sampling_mode`/`_clip_min`/`_clip_max`
(`sequence_truncate`, 0.1, 3.0) and `max_admission_attempts` (3). The OLMo 3
recipe (and with it `active_sampling`) stays rejected until veRL has active
sampling; `truncation_penalty` is applied for GRPO and DAPO.

## Current support and qualification boundary

The current adapter accepts the **Qwen 3.5** and **LFM2.5** model families
(LFM2.5 GPU-checked on veRL post8), for:

- GRPO with fresh trajectories owned and scored by a Verifiers environment.
- On-policy distillation in which a Qwen 3.5 teacher scores the exact token ids
  generated by a Qwen 3.5 student on those trajectories.

The backend name is intentionally not Qwen-specific. Other model families must
be added to this qualification matrix only after an end-to-end GPU test covers
model loading, rollout, optimization, actor-to-vLLM weight synchronization,
checkpoint recovery, export, and native Verifiers trace preservation. The
adapter rejects unqualified families before starting Ray.

This first slice accepts full-parameter and LoRA updates. QLoRA and
quantization-aware updates are not qualified.

A GRPO run can continue a trained LoRA adapter (`--model-from-run` of an
adapter view). The launcher records the adapter's foundation as the model's
`base`; the worker loads that foundation as `actor_rollout_ref.model.path` and
attaches the adapter with the fork's `actor_rollout_ref.model.lora_adapter_path`
(upstream veRL: the FSDP engine calls `PeftModel.from_pretrained(...,
is_trainable=True)`). The synchronous trainer's initial weight sync then gives
the vLLM rollout that adapter before the first collection, and the adapter
keeps training. With LoRA, veRL's KL reference is the actor with the adapter
disabled, the base model, so `kl_reference: base` holds; veRL cannot keep a
frozen copy of the starting adapter, so `kl_reference: start` with `beta > 0`
is rejected at planning and launch. The adapter's `adapter_config.json` rank
must equal the binding's LoRA rank, because vLLM sizes its LoRA slots from the
binding. Any other non-foundation starting model (for example
`full-finetuned`) takes its reference from the starting checkpoint, so there
`kl_reference: base` is rejected and `start` is required. No fork change was
needed; published post3 (`18338a0e`) already carries `lora_adapter_path`.

GPU qualification of this path is blocked by the published `online-rl-verl-py313`
kind image, not by the continuation code. Packing
`qwen08b_verl_grpo_2_adapter_continuation.yaml` (Qwen 3.5 0.8B, local RTX 3070 Ti)
cannot package any Verifiers environment for that kind. Its control
environment locks Verifiers `cdd2ec76` and its backend environment
`b71ade0a`, so gsm8k-v1 0.3.0 (`cdd2ec76`) fails the backend resolution with
conflicting Verifiers URLs. gsm8k-v1 0.2.0 (`b71ade0a`) and the unpinned
alphabet-sort environment resolve, but the kind declares neither
`provided_packages` nor `backend_provided_packages`. The backend compile
therefore emits `verifiers @ git+...` without a hash, and environment
packaging rejects it ("every compiled dependency must have a sha256 hash"). The
release tooling derives provided packages only from
`profiles/<variant>.txt`, which the veRL kind lacks. The fix is a veRL kind
rebuild whose backend selects the framework's Verifiers revision and declares
Verifiers as provided in both roles; then run the package fresh and again with
`--model-from-run` of its adapter.

| Technique | Accepted family | Validation status |
| --- | --- | --- |
| GRPO | Qwen 3.5 | Qwen 3.5 0.8B ordinary BF16 LoRA qualified locally on GPU |
| On-policy distillation | Qwen 3.5 student and teacher | Two-step GPU execution and retained artifacts qualified; required telemetry gate open |
| GRPO, SAMPO | LFM2.5 | CPU renderer and export tests; two-update 8 GB GPU check passed on post8 (`verl-vortex-lfm12-check-20260929-r6`); VORTEX and SAMPO four-update TRL/veRL parity pairs on the workstation (Phase 6) |

The complete backend release is therefore not yet production-qualified.

## Runtime isolation

veRL is not installed into the main repository environment. The current TRL
lock and the inspected veRL/Qwen 3.5 stack require different Transformers and
vLLM versions. Shared execution values use normalized `runtime` names, while
veRL-native launch settings use `backend_options`:

- `backend_options.python_executable`: an absolute path to the isolated environment's
  Python executable.
- `backend_options.working_directory`: an absolute path to the veRL fork checkout.
- `backend_options.source_revision`: the complete 40-character Git commit that
  must match the checkout's `HEAD`.
- `backend_options.dependency_lock_sha256`: the digest of the isolated environment lock
  used for lineage. This is recorded by the public operation even though the
  worker does not interpret it.
- `runtime.global_batch_size`: prompt groups multiplied by generations, as
  required by the public GRPO and distillation request contracts.
- `runtime.nodes` and `runtime.devices_per_node`: topology shared by training
  backends.
- `runtime.parameter_offload` and `runtime.optimizer_offload`: portable offload
  intent translated into veRL's actor/FSDP settings.

Additional trainer-native Hydra settings may be supplied through
`backend_options.hydra_overrides`. They cannot replace selected model, data,
agent-loop, or artifact paths. veRL's internal `ppo_mini_batch_size` is derived
from GRPO prompt groups and is not a public setting.

The isolated environment must contain the pinned veRL fork, its compatible
Ray/Transformers/vLLM stack, this workspace's `posttrain-common`,
`posttrain-data`, and `posttrain-train` packages, the pinned Verifiers
environment packages, `renderers` with Qwen 3.5 support, `datasets`, and
`huggingface-hub`.

For a multi-node Ray run, the run workspace, portable bridge snapshot, and
Verifiers trace path must be mounted at the same absolute paths on every node.
The binding's `runtime.nodes` and `runtime.devices_per_node` must multiply to
the training target's world size. Distillation may separately provide
`runtime.teacher_nodes` and `runtime.teacher_devices_per_node`; the teacher
tensor/data/expert parallel product must exactly partition its target world
size.

The launcher writes `posttrain-verl-launch.json`, a portable Verifiers bridge
snapshot, the materialized rollout parquet, the agent-loop configuration, and
native logs inside the run's trainer directory. It invokes the isolated worker
without a shell. The worker verifies the fork commit before downloading pinned
model snapshots or starting Ray.

## Environment and token contract

`PosttrainVerifiersAgentLoop` adapts veRL's already-loaded rollout server to the
framework's `PolicyGenerator`. The existing Verifiers bridge continues to own
episode sequencing, tools, rewards, truncation, and native traces. The agent
loop returns the exact prompt ids, completion ids, per-token rollout log
probabilities, environment response mask, scalar reward, and trace identity to
veRL. Multi-process trace appends use an operating-system file lock.

For distillation, veRL's native teacher server uses the already-validated
student/teacher tokenizer fingerprint equality and the `k1` sampled-token loss.
This slice sets `use_task_rewards=false` and uses veRL's policy-gradient form
of the sampled-token `k1` objective. The gradient is therefore taken through
the current student log probability while Verifiers still owns and preserves
the trajectory evidence.

## Single-GPU phase lifecycle

On one GPU, rollout and optimization time-share device memory. Do not interpret
vLLM's `gpu_memory_utilization` as a permanent partition reserved during
backward. The qualified synchronous lifecycle is:

```text
offload actor and optimizer
  -> wake vLLM weights and KV cache
  -> generate the complete rollout batch
  -> sleep vLLM and discard KV cache
  -> restore actor and optimizer
  -> compute actor logprobs, advantages, backward, and optimizer step
  -> stage the LoRA adapter on CPU and offload actor state
  -> wake vLLM weights
  -> synchronize the adapter
  -> wake the KV cache for the next rollout batch
```

`free_cache_engine=true` enables the rollout sleep boundary. Adapter mode uses
sleep level 1 so vLLM can retain its immutable base backup in host RAM while
releasing GPU weights and KV cache. The fork stages the updated adapter before
waking vLLM weights, avoiding overlap between the trainable actor and rollout
model during synchronization.

## Qualification checkpoint and 32K target

Run `artifacts/automationbench-verl-qwen35-08b-qualification-23` used the
following profile on an RTX 3070 Ti:

| Area | Qualified value |
| --- | --- |
| Model/update | Qwen 3.5 0.8B, BF16 LoRA rank 8 over language `o_proj` and `down_proj` |
| Work | 2 prompts, 8 generations per prompt, 2 optimizer steps |
| Environment | AutomationBench `limited_zapier`, 50 turns, 1800-second rollout timeout |
| Sequence capacity | 8192 model length, 2048 prompt cap, 6144 completion cap, 512 tokens per turn |
| vLLM | `gpu_memory_utilization=0.70`, `max_num_seqs=4`, `max_num_batched_tokens=8192`, eager mode, sleep enabled |
| Actor | FSDP2, parameter and optimizer offload, gradient checkpointing, Torch fused PPO head |
| Entropy | dense-FSDP chunking enabled, chunk size 256, FSDP entropy compilation disabled |
| Worker concurrency | 2 agent-loop workers, 2 reward workers, verifier/tool work asynchronous on CPU |

This 8192-token run is an integration and memory-lifecycle checkpoint. It does
**not** satisfy the product requirement that the backend support at least a
32768-token context window. The next GRPO qualification must use this rollout
target:

| Area | Required 32K target |
| --- | --- |
| Model/update | Qwen 3.5 0.8B, ordinary BF16 LoRA; no QLoRA requirement |
| Sequence capacity | 32768 model length, 8192 initial-prompt cap, 24576 trajectory/completion cap |
| KV cache | Start with normal FP16 KV for the release run; K8V4 is capacity-tested but currently fails the Qwen 3.5 matched recall gate |
| Scheduler | chunked prefill, `max_num_batched_tokens=4096`, initially `max_num_seqs=4` |
| Correctness | no speculative decoding in the first TurboQuant qualification |
| Training gate | complete rollout group, old logprobs, advantages, backward, optimizer step, adapter sync, and a later post-update rollout |
| Long-context gate | at least one separate rollout reaches beyond the old 8192-token boundary and preserves a correct Verifiers trace |

`max_num_batched_tokens=4096` is intentionally smaller than
`max_model_len=32768`. Chunked prefill bounds one scheduler iteration's prefill
work without reducing the length of an individual sequence.

TurboQuant K8V4 was evaluated because it compresses the rollout
engine's keys and values while leaving the BF16 model and LoRA training
representation unchanged. Qwen 3.5 0.8B has six full-attention layers among its
24 text layers; the remainder use linear attention. Its raw BF16 full-attention
KV payload is approximately 384 MiB for one fully occupied 32K sequence before
allocator and hybrid-cache alignment overhead. K8V4 reduces that variable
payload. In the vLLM 0.25.1 probe it exposed 776,722 cache tokens versus
291,328 for the matched normal-cache control, approximately 2.67 times the
capacity. The normal cache already reported 8.89 concurrent 32768-token
sequences at the selected 0.70 budget, so K8V4 is not necessary for the initial
four-sequence release profile.

K8V4 is not currently quality-qualified for Qwen 3.5 0.8B. The FP16 rollout
control recalled a code placed at the beginning of prompts with 8192, 16384,
24576, and 32700 input tokens. K8V4 failed all four matched cases, even though
it successfully generated short answers. This is a model/backend compatibility
failure, not an out-of-memory result. The 32K GRPO gate must therefore use the
normal FP16 KV cache unless a corrected vLLM build passes the same matrix.

The optimization has a strict boundary: it helps vLLM rollout memory only. It
does not compress actor activations, vocabulary projection work, gradients, or
optimizer state during backward. The fused PPO head, gradient checkpointing,
entropy chunking, phase sleep/offload, and adapter-first synchronization remain
required. A 32K engine initialization alone is therefore not qualification.

The 0.70 budget is rollout-phase capacity. In the qualified run, vLLM used a
3.01 GiB KV cache and total GPU usage reached about 7.2 GiB during generation.
After sleep, its worker retained only about 268 MiB of CUDA process state while
the actor ran. The fused actor peaked at 3.5327 GiB allocated.

`max_num_seqs` controls ready sequences scheduled by vLLM; it is not the number
of rollouts. Verifier environments and tool servers remain asynchronous in host
RAM. When one environment waits on a tool, vLLM can serve another ready turn.
The local host had roughly 40 GiB available RAM, so GPU scheduling—not verifier
process memory—was the relevant concurrency constraint.

## Native MTP rollout acceleration

The veRL adapter accepts native MTP through the existing backend-neutral
`InferenceBinding.engine.speculative_config` selection:

```yaml
engine:
  dtype: float16
  kv_cache_dtype: auto
  gpu_memory_utilization: 0.65
  max_model_len: 32768
  max_num_batched_tokens: 4096
  max_num_seqs: 4
  speculative_config:
    method: mtp
    num_speculative_tokens: 1
```

The adapter translates this to `actor_rollout_ref.model.mtp.enable=true`,
`enable_rollout=true`, `enable_train=false`, and veRL's native method/token
fields. Other speculative methods are rejected in this first veRL slice. The
canonical method is `mtp`; the older model-family-specific aliases are not
stored in framework bindings.

This is rollout acceleration, not MTP-loss training. The latter changes the
optimization objective and current veRL documentation supports it only through
Megatron/Megatron-Bridge. The Qwen 3.5 FSDP2 LoRA backend intentionally leaves
`enable_train=false`. Even so, `mtp.enable=true` loads the checkpoint's native
auxiliary head into the actor, so a full backward memory gate remains required.

Qwen 3.5 0.8B revision
`2fc06364715b967f1860aea9cf38778875588b17` contains one native MTP layer and
the corresponding tensors. On the RTX 3070 Ti, vLLM 0.25.1 MTP-1:

- produced token-identical deterministic short outputs to the normal control;
- recalled the beginning-of-context code at 8192, 16384, 24576, and 32700
  input tokens;
- accepted 133 of 150 short-workload drafts (88.67%) and 30 of 32 long-context
  drafts (93.75%);
- reported capacity for 8.43 concurrent 32768-token requests;
- completed level-1 sleep plus separate weight and KV-cache wake;
- used about 501 MiB more GPU memory than the matched non-MTP rollout.

The measured short-probe generation time improved from 3.71 to 3.27 seconds,
but that includes JIT effects and is not a throughput claim. At a 0.70 rollout
budget MTP left only about 200 MiB free; the local candidate uses 0.65 and still
has enough cache capacity for four 32K sequences.

vLLM 0.25.1 exposes aggregate speculative counters through its metrics
snapshot, but does not populate the per-request
`request_spec_decode_stats` field that veRL currently checks. The standalone
probe records aggregate acceptance. Production qualification additionally
requires normalized run-level acceptance metrics or a verified replacement
for the missing per-request bridge.

The full lifecycle gate passed in
`artifacts/automationbench-verl-qwen35-08b-mtp-qualification-05`: two complete
Verifiers GRPO steps, 32 trajectories, non-zero gradients, checkpoint and
adapter export, adapter synchronization after both updates, and a second
post-update MTP rollout. The real colocated profile required
`gpu_memory_utilization=0.55` and 4096-token chunked prefill; 0.65 OOMed during
four-sequence prefill because the actor worker retained additional CUDA state.

Normalized acceptance telemetry is now available for synchronous GRPO. The
fork snapshots vLLM's aggregate Prometheus counters after each completed
rollout batch and before sleep, computes deltas from the previous snapshot,
and emits `rollout/spec_num_drafts`, `rollout/spec_num_draft_tokens`,
`rollout/spec_num_accepted_tokens`, `rollout/spec_accept_rate`, and
`rollout/spec_accept_length`. Qualification run `-06` measured 79.03%
acceptance before the first update and 81.67% after adapter synchronization.
These are batch-level metrics; vLLM 0.25.1 still does not expose per-request
attribution. The run evidence is retained in the tracked run/artifact backend,
not in a checked-out local `artifacts/` directory.

## Required memory optimizations

The qualified profile depends on all of the following behaviors:

1. **Phase-based sleep and offload.** vLLM releases weights and KV cache before
   actor computation; FSDP offloads actor parameters and optimizer state before
   rollout.
2. **Adapter-first synchronization.** The fork collects the LoRA adapter on CPU
   before waking rollout weights. Waking first exceeded the 8 GiB device during
   post-update synchronization.
3. **Dense-input chunked entropy.** veRL's FSDP
   `use_remove_padding=False` branch previously bypassed the configured chunked
   entropy function and attempted a multi-gigabyte softmax allocation.
4. **Qwen 3.5 fused PPO head.** `model.use_fused_kernels=true` with
   `fused_kernel_options.impl_backend=torch` computes vocabulary projection,
   selected-token logprobs, and entropy in token chunks. The unfused actor
   materialized full sequence-by-vocabulary logits and exhausted 8 GiB during
   backward.
5. **Disable nested FSDP entropy compilation.** Public
   `actor.use_torch_compile=false` does not disable
   `actor.fsdp_config.use_torch_compile`. Set the nested backend override
   explicitly; otherwise varying sequence lengths trigger repeated entropy
   recompilation and retain avoidable CUDA memory.
6. **Match timeout to queueing.** Turn count, token capacity, active vLLM
   sequences, and rollout wall-clock timeout must be tuned together. A
   300-second timeout with 16 rollouts and one active sequence caused later
   rollouts to time out before their first token.

These are backend implementation details, not new public GRPO concepts. The
portable selections remain model/context/turn/timeout/offload/concurrency
values. veRL-only fused-kernel, entropy, checkpoint-bucket, and worker settings
belong in `TrainingBinding.backend_options.hydra_overrides`.

The completed 8K qualification used the same actor and lifecycle settings shown
below. The rollout block is updated to the required 32K release target:

```yaml
rollout_binding:
  engine:
    max_model_len: 32768
    max_num_batched_tokens: 4096
    max_num_seqs: 4
    gpu_memory_utilization: 0.70
    enable_chunked_prefill: true
    dtype: float16
    kv_cache_dtype: auto

actor_rollout_ref:
  model:
    use_remove_padding: false
    enable_gradient_checkpointing: true
    use_fused_kernels: true
    fused_kernel_options:
      impl_backend: torch
    lora_rank: 8
    lora_alpha: 16
    target_modules: ".*language_model.*[.](o_proj|down_proj)$"
  actor:
    strategy: fsdp2
    entropy_from_logits_with_chunking: true
    entropy_from_logits_chunk_size: 256
    fsdp_config:
      param_offload: true
      optimizer_offload: true
      use_torch_compile: false
  rollout:
    gpu_memory_utilization: 0.70
    max_model_len: 32768
    max_num_batched_tokens: 4096
    max_num_seqs: 4
    dtype: float16
    free_cache_engine: true
    enable_sleep_mode: true
    engine_kwargs:
      vllm:
        kv_cache_dtype: auto
    agent:
      num_workers: 2
    checkpoint_engine:
      update_weights_bucket_megabytes: 16
reward:
  num_workers: 2
data:
  dataloader_num_workers: 1
```

veRL still calls the private actor fields `ppo_mini_batch_size` and
`ppo_micro_batch_size_per_gpu` for GRPO. The adapter derives them from prompt
groups and per-device batching; they are not exposed as public PPO concepts.

## AutomationBench environment profile

The pinned Zapier benchmark defaults to the `zapier` meta-tool interface:
`search_tools` discovers actions and `execute_tool` invokes one. The original
port accidentally made optional API mode the default. The environment package
now keeps three explicit modes:

- `zapier`: upstream-compatible discovery and execution meta-tools;
- `limited_zapier`: only the concrete task-required actions, used by the 0.8B
  qualification as a small-model curriculum;
- `api`: the separate REST-like search/fetch/base64 surface.

Tool mode is an environment selection, not a veRL override. The qualified run
uses the original task prompts unchanged, a non-thinking Qwen 3.5 renderer,
text-only vLLM initialization, and exact concrete tools for tasks 194 and 198.
It does not inject tool guidance into the prompt. Native Verifiers traces remain
the replay authority for rewards, tool calls, turn count, errors, and world
state.

The 50-turn and 32768-token values are capacities, not targets. The completed
checkpoint had an 8192-token capacity, and its trajectories used one to three
sampled turns and 120-1360 completion tokens.
Keeping realistic capacity still matters because tool responses expand later
prompts and because future tasks may require longer interaction.

## Diagnostic history

| Symptom | Cause | Resolution |
| --- | --- | --- |
| vLLM cannot allocate one 8192-token cache block | rollout budget was on the minimum boundary | use a measured rollout-phase budget rather than a tiny static reservation |
| zero trainable branches after several minutes | queued rollouts hit the old 300-second harness timeout | expose and raise the environment rollout timeout |
| 1.6-2.3 GiB allocation in old-logprob entropy | dense FSDP ignored entropy chunking | fork fix plus GPU regression test |
| 2 MiB failure with only 43-45 MiB free in actor update | unfused full-vocabulary logits consumed the device | enable Qwen 3.5 Torch fused PPO head |
| OOM while waking vLLM after optimizer step | adapter collection happened after rollout weights woke | stage adapter before weight wake |
| BF16 K8V4 warmup fails on Ampere | Triton cannot cast BF16 keys directly to FP8 in this stack | use an FP16 rollout copy; actor and LoRA remain BF16 |
| K8V4 misses beginning-of-context code while normal KV recalls it | Qwen 3.5 hybrid-model quality regression in the vLLM 0.25.1 TurboQuant path | keep K8V4 experimental and run the 32K GRPO gate with normal FP16 KV |

Do not reduce the required 32768 context merely to make a training run pass.
Qualification must retain a complete rollout batch, backward pass, optimizer
step, adapter synchronization, and a later rollout using updated weights.

## Fork-owned changes

The maintained CarbonTeq fork is published at immutable SAMPO candidate
revision
`553280b88afe4e7fbc4aefeff27bbf0a22e7c048` on
`carbonteq-ai/verl:main`. It is based on upstream veRL
commit `a35908ca3c9632859c58d6a2855d858918ae21dc`, contains the previously
published Qwen 3.5 QLoRA and runtime-counter work, and adds the SAMPO
extension. The SAMPO implementation itself is commit
`8a718e5be7a107587f63967336ece333a5c160e1`.

A published runtime-delta candidate has been reconstructed from that exact
published revision as commit
`8aa0b356d462568a92dedab642bba54aae37475d` on branch
`codex/runtime-release-qwen35`. It adds:

- compatible `orjson` and Transformers `<5.15` dependencies plus the exact
  CarbonTeq vLLM maintenance commit selected by the separately locked runtime;
- `verl/workers/engine_workers.py`: stage LoRA adapter tensors before waking
  colocated rollout weights;
- `verl/workers/engine/fsdp/transformer_impl.py`: honor chunked entropy for
  dense no-remove-padding inputs;
- `verl/models/transformers/qwen3_5.py`: retain attention dispatch through the
  generated FSDP2 wrapper;
- `verl/trainer/ppo/metric_utils.py`: retain the raw response-token total;
- the synchronous vLLM/trainer boundary: emit step-local MTP counters instead
  of process-lifetime totals.
- the core V1 replay buffer: enforce
  `algorithm.filter_groups.max_num_gen_batches` as a bounded candidate budget
  for DAPO and SAMPO instead of depending on an external recipe entrypoint;
- the V1 advantage path: retain an explicit SAMPO prompt-group identity, turn
  spans, anchor-state keys, and step rewards when reconstructing the optimizer
  batch from TransferQueue. Replay-key parsing remains a compatibility fallback,
  not the grouping contract.

The current V1 SAMPO release delta is published at
`5433d1c297870207c335108dcaac42f8da6f59bd` on branch
`codex/sampo-v1-metadata`.

The dense-distillation parent is published at
`c3f49b9117b882fa888e25e4a771461e13167848` on branch
`codex/distill-dense-teacher-logprobs`. In addition to the preceding maintained
delta, it aligns dense and jagged teacher log probabilities to response tokens
without reading unused TensorDict backing storage and treats fully masked
synthetic padding microbatches as zero-contribution batches. The paired runtime
kind preinstalls the Verifiers harness prerequisites so parallel rollout
workers never race while mutating the container package database.

The current immutable CarbonTeq veRL release candidate is `0.9.0.dev2`, source
commit `808923d487aa2c524fda02cf5289110541b4221f`, and tag
`carbonteq-v0.9.0.dev2`. Its wheel and source distribution were built manually
in the fork, published byte-for-byte to `carbonteq/dev` by Posttrain workflow
`31649999160`, and read back from that index. In addition to the dev1 release
delta, it preserves repaired three-dimensional position IDs through nested
TensorDict minibatch selection. The candidate has passed the focused Python
3.13 CPU suite, wheel install, focused Ruff/diff checks, and the bounded GPU
canary `verl-dev2-sampling-canary-20260813`. That run completed one optimizer
step and retained the adapter, summary, trace-sync receipt, and two native
traces while resolving the selected non-default sampling policy. Workflow
`31655220576` then promoted the same bytes server-side to `carbonteq/stable`
and verified their hashes and a clean install.

The previous dev1 matching kind image is retained as historical evidence at
`registry.lan/carbonteq/posttrain-kind-online-rl-verl-py313:0.9.0.dev1`.
Its OCI index digest is
`sha256:5684281f0f85ab741a156f1a92e11062a0e910f58aad03a488e8a2188db2421a`
(linux/amd64 manifest
`sha256:766ba146f5b1aa97d8557ca07b957e7c2ae3c57e786ec3e77ef84e88babdde07`).
Registry readback verified the Posttrain source revision
`c70e79ec9f07aa2076fe2534efea3bd998242987`, the veRL source revision
`a6fe39c22719ec981ed8544ad8feffd59995cc13`, and lock digest
`df7769f306ef8606fed37fd89c3fa2589ac72f39a45e4743816368a1acffe69f`.
The image passed its real Docker/Bake import smoke before publication.

The published SAMPO revision adds:

- `verl/trainer/ppo/core_algos.py` and
  `verl/trainer/ppo/ray_trainer.py`: register SAMPO's GiGPO-style hierarchical
  advantage estimator, validate token-aligned turn metadata, and combine the
  result with the existing GSPO actor loss.

The current delta passed 68 focused Python 3.13 CPU tests with 2 expected
skips, plus focused Ruff and diff checks. It contains no `runtime/`
environment, `sitecustomize`, or vLLM monkey-patch. The separately maintained
CarbonTeq vLLM fork owns the TurboQuant cache-reshape correction. TurboQuant
remains unqualified. Its DAPO/SAMPO-only and combined MTP matrix is deferred
from this release and must not be inferred from baseline or MTP-only results.

The fork's root `CARBONTEQ_FORK.md` is the maintained delta ledger. The
published revision is independently GPU-qualified for the baseline two-step
SAMPO configuration described below. MTP and TurboQuant variants remain
separate qualification gates.

### SAMPO operating configuration

The correctness audit replaces the historical `sequence_clip` and intermediate
GSPO mappings with dedicated `sampo_token_credit`. This preserves a geometric
sequence-ratio value with token-local credit and avoids GSPO's additional
log-ratio cap. Legacy post8 (`ef1c37715fa75de5973ae5b3c398383cd7e0093d`)
lacks this loss and is rejected for SAMPO at plan construction and again at
worker override construction. Pins/images remain unchanged pending adoption.

Executing the exact pinned GSPO, sequence-clip, aggregation, and masked helper
bodies shows zero opposing-credit gradients for `sequence_clip`, and
approximately [-0.5, 0, +0.5] for GSPO. The signed clipping cases also preserve
local credit. The retained correctness runners and raw receipts are external
under `/home/hammad/experiments/posttrain-correctness/2026-10-01`. This isolates
the actual objective math without importing Ray; full V1 worker, KL integration,
and distributed parity qualification remain open. The existing GSPO path caps
sequence log ratios at 10 for stability, unlike TRL's uncapped sequence ratio;
do not substitute it for the corrected SAMPO objective. Historical qualification
below does not certify runtime-image adoption of the newly selected composition.

The framework's typed SAMPO manifest maps to:

```text
algorithm.adv_estimator=sampo
algorithm.sampo.discount_gamma=<SAMPOSettings.discount_gamma>
algorithm.sampo.step_advantage_weight=<SAMPOSettings.step_advantage_weight>
algorithm.sampo.advantage_normalization=<mean|mean_std>
actor_rollout_ref.actor.policy_loss.loss_mode=sampo_token_credit
actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean
```

The Verifiers agent loop emits `sampo_prompt_group_id`, `sampo_turn_lengths`,
`sampo_turn_spans`, `sampo_anchor_state_keys`, and `sampo_step_rewards`. The
fork aligns the stable per-turn lengths to its materialized response mask and computes
episode-relative and anchor-relative advantages on the driver. The fork's core
V1 replay buffer supplies bounded replacement sampling for reward-constant
groups. A project training binding needs only the veRL interpreter, worktree,
and source revision; it no longer carries a second recipe checkout. Select
`backend_options.source_revision` as
`5433d1c297870207c335108dcaac42f8da6f59bd`.

The first dstack SAMPO attempt with the locked runtime reached advantage
computation on the RTX 4090 without the earlier CUDA illegal-memory-access
failure, then exposed a V1 TransferQueue omission: the agent loop had emitted
the SAMPO metadata, but `_compute_advantage()` had not selected it. The fork
regression above closes that source defect.

Run `verl-sampo-4090-extra-fields-20260729` retained all
eight expected Verifiers traces and reached the estimator, proving that rollout
completion and metadata propagation were complete. It then exposed a second
V1 boundary defect: SAMPO grouped by the materialized trajectory `uid` rather
than a stable prompt identity. A later key-parser run retained eight traces but
produced incomplete `[2, 2, 4]` groups. Those traces contained two dataset
`example_id` values with four trajectories each. Fork revision
`722595be16f9ac839d8f9c34efdb6bbff788b3ad` therefore consumes an explicit
`sampo_prompt_group_id` emitted from the dataset example and reconstructs
absolute optimizer spans from per-turn policy-token lengths plus the
materialized response mask. Its regressions cover opaque TransferQueue keys
and masks containing environment-token gaps.

Baseline qualification run `verl-sampo-96gb-vllm-fork-20260730` exercised
immutable veRL revision `5433d1c297870207c335108dcaac42f8da6f59bd` with the
CarbonTeq vLLM fork on the 96 GB RTX PRO worker. It completed two optimizer
steps with eager rollout, retained 28 native Verifiers traces, and published
the selected LoRA adapter, recovery checkpoint, retention manifest, and
summary. The run emitted episode- and turn-level advantages, a mean anchor
group size of 4, and sparse-reward projection metrics at both steps. Provider
exit code 0 reconciled with succeeded tracking and no missing artifact roles.

### Fleet scheduling

Revision-2 qualification selections use
`targets/carbonteq-cuda-24gb-plus`: one CUDA GPU with at least 24 GB and no
hostname constraint. dstack may therefore place the bounded 0.8B veRL jobs and
the colocated 2B teacher-score distillation job on either the RTX 4090 worker
or the RTX PRO worker. The original revision-1 selections remain pinned to the
96 GB worker so previously retained evidence keeps its exact target meaning.
Jobs whose measured peak or context requirement exceeds 24 GB must continue to
select a larger target rather than relying on a preferred hostname.

The bounded replacement behavior adapts the Apache-2.0 DAPO semantics from
`verl-project/verl-recipe` commit
`230ee612279d552a4f34ecbfab931c213abd514d`; the maintained implementation and
tests now live in the CarbonTeq veRL fork.

This composition follows the official ARL-Arena SAMPO extension at
`a25a2a229c85431b421ac785fa5f375a99b2072a`: hierarchical GiGPO advantages
plus GSPO policy loss. The framework retains one complete Verifiers trajectory
per optimizer row, so the sequence ratio covers all sampled policy tokens while
turn spans receive their own anchor-relative credit.

## Status and release gate

The adapter, deterministic translation, backend dispatch, Qwen 3.5 preflight,
portable Verifiers bridge, and custom agent-loop code have CPU unit coverage.
Qwen 3.5 0.8B GRPO's 8K lifecycle is GPU-qualified by a two-step
AutomationBench run on an 8 GiB device. It preserved 32 native traces and
produced reward variance in every
prompt group, completed tool-using multi-turn trajectories, reported gradient
norms `0.2127731889` and `0.2282306403`, synchronized updated weights before the
second rollout batch, and exported 30 changed LoRA B tensors containing 245,760
non-zero elements. Focused validation passed 19 framework/environment tests and
7 veRL lifecycle/FSDP tests.

Production qualification still requires the 32K GRPO gate using the qualified
normal FP16 KV path and complete required distillation telemetry. The two-step
distillation GPU execution and artifact gate is complete. The baseline
multi-turn SAMPO GPU gate is complete. MTP-only, TurboQuant-only, and combined
MTP plus TurboQuant DAPO/SAMPO configurations remain explicitly unqualified.
TurboQuant-only and combined configurations are deferred from this release;
MTP-only DAPO and SAMPO remain active release gates.
Do not describe the backend as production-qualified until both commands below
have been represented as catalog/work-package selections and completed:

1. A Qwen 3.5 GRPO run configured for a 32768-token context with normal FP16 KV
   cache that performs at least one optimizer step and then
   generates with synchronized updated weights. **The equivalent 8K lifecycle
   gate is complete; 32K remains open.**
2. A Qwen 3.5 student/teacher distillation run that performs at least one
   optimizer step over the exact student-generated token ids. **Run
   `verl-distill-shared-pool-retentionfix-20260730` completed two steps and
   retained 16 traces plus the adapter, summary, and retention manifest.
   Projection of required `scored_tokens` and `teacher_failures` telemetry
   remains open.**

Both runs must produce an exported model or LoRA adapter, a recovery checkpoint,
a normalized training summary, and native Verifiers traces. The execution plan
is [verl-qwen35-grpo-distillation.md](../../plan/verl-qwen35-grpo-distillation.md).

## References

The published math parity candidate adds stable small-delta k3,
early excluded-score masking in the PPO loss wrapper, and opt-in
`sampo_token_credit` without changing native GSPO. Its130 focused fork CPU
checks and48 prior Posttrain math checks pass. The current normalizer selects
the corrected loss with an explicit source gate; runtime pins/images and
production recipes still require separate adoption qualification. See
[the current parity audit](../../research/evidence/correctness-matrix/posttrain-cross-backend-parity.md)
and the fork's `CARBONTEQ_FORK.md`; model/distributed and artifact gates remain
open.

- [vLLM release notes: TurboQuant hybrid-model and uniform-quantization support](https://github.com/vllm-project/vllm/releases)
- [TurboQuant paper, ICLR 2026](https://openreview.net/pdf/86df3c70aa9b7035c407e886e8238951a5d6ec23.pdf)
- [vLLM TurboQuant follow-up tracker](https://github.com/vllm-project/vllm/issues/40069)

## Singleton FSDP accumulation qualification

Posttrain SAMPO now selects `sampo_token_credit`, the uncapped geometric
sequence-ratio loss with token-local credit used by the qualified math probes.
The compatibility gate accepts published candidate
`d8e472db822f2916ed81a408b8d28192be95e678` for that loss and rejects legacy
post8 SAMPO launches instead of substituting GSPO. Historical fork capability
sets do not gain the new loss. GRPO/GDPO/CAPO mappings remain unchanged.
This is a launcher correctness repair, not runtime-image adoption: existing
post8 pins/images need separate publication and release qualification before
SAMPO can run through those defaults. Corrected native-source parity and
real model/optimizer evidence live in the correctness campaign plan.

Published candidate source
[`d8e472db822f2916ed81a408b8d28192be95e678`](https://github.com/carbonteq-ai/verl/commit/d8e472db822f2916ed81a408b8d28192be95e678)
keeps synchronization enabled for a one-rank data-parallel group. Deferred sync
has no communication benefit there and triggers a Torch2.13 FSDP2 backward
failure for unused independently sharded branches, including vision modules
in text-only Qwen execution. Multi-rank deferral remains unchanged.

The12-test synchronization suite passes, including BF16/FP16 CUDA accumulation
against closed-form gradients and existing two-rank Gloo equivalence. Six new
regressions fail against the previous source. Complete collected Qwen
AutomationBench traces now apply six SAMPO updates across ordinary FP16,
diagnostic FP32-delta-region FP16 and ordinary BF16. A two-update native LFM
FP16 regression also passes48 matrix-gradient and192 scalar-dot checks.

This is candidate-source correctness evidence. Rewards are constant in the
Qwen population, and direct updates deliberately bypass production admission.
Fresh learning, multi-rank unused branches, packed/fused paths and published
runtime adoption remain open; dependency pins and images are unchanged. See
[the native Qwen findings](../../research/evidence/correctness-matrix/native-verl-results.md)
and the fork's `CARBONTEQ_FORK.md` for the failure, controls and rebase gates.

## Entropy precision source candidate

Published source `c1e477d7d83badb4be6742c9efde483956698f01` repairs
entropy cancellation in `verl/utils/torch_functional.py`. BF16 logits[10,11]
previously returned0.5625 instead of0.582203; uniform large-offset logits could
return0 instead oflog(vocabulary size), including the chunked float32 path.
The kernel now uses normalized log probabilities, promotes half arithmetic to
float32, and handles zero-probability terms with finite values and derivatives.
Unchunked half entropy now returns float32; input gradients retain input dtype.
This changes neither the policy/KL formulas nor the default chunking selection.

The regression baseline fails24 of36 CPU cases; all36 pass after repair, as
do six CUDA BF16/FP16/FP32 controls. The related utility slice passes53 tests.
Independent represented-logit scalar cases have maximum repaired error1.87e-8.
On an8GB GPU, Qwen's full-trace controller entropy calculation exceeded memory
without chunking; the existing engine settings
`entropy_from_logits_with_chunking=True` and
`entropy_from_logits_chunk_size=64` provide the bounded qualification path.
These are probe settings, not a changed framework production default.

The repaired source passes actual Qwen BF16 controller scoring method bodies
with genuine queue/GPU worker execution and Posttrain's seq-mean-token-mean
aggregation. Score shifts, masks, initial-base reference and actor restoration
are exact; independent entropy aggregation error is5.41e-9. Three updates and
step0–3 parameters/scores/preclip gradients match the pre-repair control bitwise.
The actual entropy metric changes only1.19e-7 on this trace, so the kernel
defect does not by itself explain poor training behavior.

Runtime assets, production pin adoption, distributed entropy and fresh-task
quality remain gates. Exact evidence and the actual controller-scoring boundary
are recorded in [the short rollout findings](../../research/evidence/correctness-matrix/short-rollout-results.md).

## Candidate temperature-scaling precision correction

Published source:
`f5333c4f647494e497896eaed14160e2cd7186c4` on
`carbonteq-ai/verl`, branch `codex/posttrain-math-parity`.
Runtime images and dependency pins remain unchanged.

The source candidate promotes BF16/FP16 model logits before temperature
division in both non-fused FSDP packed/unpacked scoring routes. CUDA autocast
already returns FP32 fallback log-probabilities, but cannot recover prior
half-division rounding. Four real Qwen/LFM fixture controls reproduce saved
native scores exactly and measure maximum sampled-score differences0.080662/
0.011010 and0.153319/0.021459 for BF16/FP16 respectively. Independent scalar
checks validate the FP32 controls within1.36e-6.

The original scaling expression fails8/15 new CPU score/derivative/overflow/floor
regressions; the candidate passes15/15 and the complete focused CPU/CUDA suite
passes17/17. Six LFM native queue/model/optimizer arms apply18/18 updates and
pass36 independent losses/score derivatives,432 matrices and1,728 scalar dots.
Maximum loss error4.59e-8, derivative7.42e-11 and Adam2.14e-9; peak3.714GB.
First-gradient changes are3.07–3.13% BF16 and0.397–0.402% FP16. Later
GRPO/DAPO clipping counts change modestly; GSPO counts do not. First-update
ratios still equal1. Production pin adoption is not claimed.
Fused scoring, other engine types, larger-memory workloads and task-quality
impact remain gates. Model/head forward arithmetic and policy/KL definitions
are unchanged; resume qualification must recompute old/current scores together.

The generic implementation and regression ownership are recorded in the fork's
CARBONTEQ_FORK.md; experiment runners and raw receipts remain outside Git.

### Row-wise score-only memory follow-up

Published source: `7cf23e101ba70813a0b23392465b4a6eaf073731`,
branch `codex/posttrain-math-parity`. Production pins/images remain unchanged.

The published full-FP32 scaling source passes LFM updates but exhausts memory
in Qwen's8GB SAMPO backward gate. Allocator and offload controls do not establish
a successful full-FP32 update. The row-wise follow-up promotes each token's
half logits before normalization and avoids a full FP32 logit-gradient buffer.
Both non-fused FSDP routes use it for half score-only requests; entropy,
sum-pi-squared and distillation retain the full-FP32 path and its memory gate.

The candidate passes42 focused CPU/CUDA/route/distillation regressions and all
95 combined utility/route/distillation cases(four distributed cases deselected).
Its native qualification includes
four native Qwen/LFM BF16/FP16 SAMPO arms:12 updates,24 loss/score derivatives,
288 matrices and1,152 scalar dots. Thirty-two independent scalar score checks
agree within1.54e-7. Peak allocations3.218GB Qwen /2.014GB LFM, ordinary allocator
and no added offload. Initial parameters match; Qwen BF16 scores agree with the
full-FP32 reference within2.27e-6. BF16 clipping changes; FP16 counts stay equal.
No task-quality improvement follows from these arithmetic checks.

This score-only path bypasses optional flash CE; throughput, fused/distributed
integration, entropy memory and runtime asset/pin adoption remain gates.

### Selected normalization stability and broader row-wise qualification

Six additional native LFM GRPO/GSPO/DAPO BF16/FP16 arms qualify the published
row-wise score-only source:18 applied updates,36 independent losses/derivatives,
432 matrix checks and1,728 scalar dots pass; max loss4.73e-8, derivative7.33e-11,
worker loss6.01e-8 and Adam2.14e-9, peak2.014GB. Cached diagnostic clipping differs
by precision/algorithm; this is not a fresh quality or admission/refill claim.

Published source661bbf395e90a060acde0ec0bbed84ef67b5cee3 separately repairs
logprobs_from_logits_v2 with batch-row log_softmax before gathering in every dtype.
Absolute selected-logit minus logsumexp loses small normalizer corrections at
common offsets even in FP32/FP64. Native selected-score/temperature/FSDP-route
regressions pass68 cases, with two intentional offsets outside finite FP16 skipped;
five CPU cases fail before repair. Ruff/diff pass. Half routes/dtype remain intact.
FP32 normalized vocabulary buffers require larger-context memory/throughput
qualification. No extreme offsets have been observed in actual model traces.
Native optimizer/controller and production asset/pin adoption gates remain open;
fork ledger owns generic regressions and rebase procedure. Detailed matched
clipping/scalar evidence is in the correctness campaign findings.

Actual-model qualification (2026-10-01) exercises both repaired backend source
utilities on Qwen/LFM BF16/FP16 full-response fixtures:16 detached-logit backwards
and80 independent full-vocabulary scalar checks pass. Max score3.39e-7 and
checked derivative5.97e-10; peaks3.152GB Qwen/4.545GB LFM. Actual unshifted scaled
logits stay within[-28.44,48.75]. This closes a detached-scoring memory gate;
model/optimizer backward, throughput and task-quality attribution remain open.

### Resolved hierarchical updates: native candidate evidence (2026-10-02)

The private Posttrain adapter now uses the native veRL FSDP model, microbatch
backward, optimizer, scaler and scheduler for resolved fixed populations. An
explicit engine subclass projects only required sampled-action probabilities
through prepare_model_outputs, with FP32 tempered normalization. The model still
receives each full original causal context. This is Posttrain score arithmetic,
not qualification of veRL's stock probability kernel. Complete-score adjoints
preserve coupled objective derivatives while original contexts are replayed;
score drift is rejected before backward.

At consumer source ef1c37715fa75de5973ae5b3c398383cd7e0093d, four Qwen3.5-0.8B
BF16/FP16 arms each applied two updates: two episode minibatches over one epoch,
or one full-population minibatch over two epochs. Peak allocated memory was
about 5.05 GB on an 8 GB GPU. FP32 trainables, rank 8, alpha 16, LR 1e-4 and
temperature 0.8 were used. The two schedules expose 298 versus 596 actions;
these are correctness checks, not matched-work speed or quality comparisons.
Stock probability computation OOMed even with native activation offload; failed
logs are retained. The isolated runtime needed the locked Transformers 5.14.1
and tokenizers 0.22.2 rather than its drifted versions.

Receipts and runners remain outside Git under
/home/hammad/experiments/posttrain-correctness/2026-10-01/results/native-collection/engine-verl-qwen-*-selected.json
and the campaign working directory. Independent CPU objective/scoring/replay and
native protocol checks report 55 passed. This does not close independent native
model-gradient, exact TRL/veRL initial-state/optimizer parity, fresh collection,
resume, distributed, process-reward or multi-family gates. Public policy_updates
launching remains closed. See the living
[engine plan](../../plan/hierarchical-policy-update-engine.md).

Native checkpoint qualification uses published candidate
acad5211619aef5ed80b25e9657262f08a436b03, which already retains the FP16 scaler
in checkpoint extra state. A two-update Qwen3.5-0.8B control saves update 1 and
continues; a fresh process restores that exact boundary. FP16 matches all 24
LoRA matrices, loss/clipping, frozen scores, counters and scaler state exactly.
BF16 also matches exactly under torch deterministic algorithms with
CUBLAS_WORKSPACE_CONFIG=:4096:8. Default BF16 retains an unresolved maximum
parameter difference of 6.2473e-5. No accepted margin or kernel diagnosis is claimed.
The selected post8 source remains unqualified for FP16 resume until the existing
candidate fix is adopted through release assets and immutable pins. These
within-backend checks do not close cross-backend parity, fresh rollout,
distributed or multi-family qualification. The engine plan revision 10 records
runtime identities and external receipts; no new fork patch was required.

The explicit private `sampo-turns@1` variant now has bounded LFM BF16/FP16
mid-population recovery evidence at candidate
`acad5211619aef5ed80b25e9657262f08a436b03` (engine plan revision 26).
Three-update native controls checkpoint after update 1; fresh processes restore
the sealed resolved objective, prepared credit, frozen scores and native
optimizer/scaler state. Their two remaining events and all 24 final adapter
matrices match exactly. This includes the fully clipped FP16 second update;
optimizer momentum still changes parameters and is preserved on resume.
Revision 25 separately verifies exact TRL/veRL BF16 scores and parameter
transitions for this fixture under identical initial adapter tensors. Native
initialization with equal seeds alone differed. No additional fork patch or
consumer pin change was needed for these checks. The
[engine plan](../../plan/hierarchical-policy-update-engine.md) records exact
runtime/model identities and external receipts. Candidate release adoption,
public collection/launch wiring, distributed execution, informative Gemma and
full release validation remain open.
