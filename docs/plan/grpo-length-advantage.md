# GRPO length advantage: shorter reasoning per turn among safe successes, with a fixed share of the update

This ExecPlan is a living document. The sections `Progress`, `Surprises & Discoveries`, `Decision Log`, and
`Outcomes & Retrospective` must be kept up to date as work proceeds. It follows `docs/templates/PLAN.md`. It
supersedes the step bonus of `docs/plan/grpo-group-length-bonus.md` (same branch, not yet pushed) and keeps that plan's
`outcome_reward` and `train/grpo-projected@1` unchanged.

## Purpose / Big Picture

Thinking models trained with reinforcement learning on multi-turn agent tasks think more each update. We want GRPO to
keep finishing tasks safely while reasoning less *per step*. After this change a work package can select, in catalog
settings only, a *length advantage*: inside each prompt group (the `num_generations` attempts at one task), the attempts
that are safe successes are compared by their average thinking tokens per assistant turn; each gets a separate length
advantage (shorter than its siblings is positive), which is added to the ordinary outcome advantage with a fixed weight,
scaled by how easy the task was for the group, and applied only to the reasoning tokens. A run shows it working in its
metrics: per-turn thinking of safe successes falls across updates while turns per attempt and safe successes hold, and
the length term's share of the update stays near its configured target.

Terms used below. *GRPO*: group-relative policy optimization; an attempt's *advantage* is how much better its reward is
than its group's average, and the update raises the probability of the attempt's tokens in proportion to it. *Dr. GRPO*
scaling: advantages are not divided by the group's standard deviation (`advantage_scaling: none`). *Safe success*: the
task succeeded and the attempt made no harmful write. *Reasoning tokens*: the tokens of a turn before its end-of-thinking
marker (`</think>` for Qwen3.5). *Push share*: a term's fraction of the summed absolute group-centred advantage of a
round. *Resolved policy-update engine*: Posttrain's update path selected by `GRPOSettings.policy_updates`, which builds
explicit per-token advantage arrays (`packages/train/src/posttrain/train/update_credit.py`).

## Why the step bonus is not enough (evidence from 2026-12-09)

The step bonus (+0.1 to the shortest safe success by total thinking per attempt) ran for 12 updates on AutomationBench
from the CRSD-SFT-120 v2 checkpoint 10 (Qwen3.5-4B, 32 tasks x 4 attempts, record in
`../automationbench-posttrain/docs/plan/automationbench-grpo-step-reward-run.md`). Per-attempt thinking stayed at
5.2-5.8k tokens. The reward-shape analysis of rounds 1-10 (1,280 attempts) found three causes:

1. Wrong unit. In groups with both safe and unsafe attempts, safe successes thought 190-950 tokens more per attempt but
   only 20-105 more per turn: they take more turns because they do more of the required work. Per-attempt length mixes
   "did more steps" with "reasoned more verbosely", and failures mostly end by the agent stopping itself (41-49 of about
   50 failures per round), not at the turn cap.
2. No guaranteed weight. The bonus was 4-6% of the push; success 50-57%, harm 20-26%, partial credit 18-20%. Because
   successes think more in total, the outcome terms reward longer thinking and cancel the bonus: the correlation of
   advantage with thinking was -0.04 to +0.10.
3. Wrong tokens. A sequence-level advantage moves tool-call and turn-ending tokens as much as reasoning tokens.

## Baseline amendment

`docs/post-training/05-apis.md` (amended on this branch for `length_bonus`) is revised in the same commit as the code:
`GRPOSettings.length_advantage` replaces `GRPOSettings.length_bonus`, requires `policy_updates` (the resolved engine)
and a reward projection through `train/grpo-projected@1`, and applies a separately computed length advantage to
reasoning tokens only. Reward meanings (success, harm) remain on the environment; weights, bounds, the floor and the
target share remain settings. No new seat.

## Progress

- [x] (2026-12-09) Evidence and design (sections above and Decision Log).
- [ ] Milestone 1: per-turn reasoning counts on `AgenticTurn` and per-round measurement metrics.
- [ ] Milestone 2: settings and the pure `length_advantages` function with tests.
- [ ] Milestone 3: token-scoped integration in the resolved scalar credit, telemetry, validation ladder, commit.
- [x] (2026-12-09 08:55) Milestone 4 code: runner patches for arm 44 (`length_advantages`, `reasoning_mask`,
  per-position advantages in `pg_sequence`/`episode_loss`, flags `--online-grpo-length-adv-*`), floor 333 tokens per
  turn (25th percentile of checkpoint 10's safe successes, arm 41 round 1), 7 tests pass. Snapshot:
  `../automationbench-posttrain/scripts/experiments/length-advantage-arm44/`.
- [ ] Milestone 4 run: on a RunPod RTX PRO 6000 via the ai-infra dstack fleet (user, 2026-12-09), against the
  step-bonus run.
- [ ] Milestone 5: the Posttrain run once 0.5.0 job images exist.

## Surprises & Discoveries

- Observation: 32 episodes in flight, not 64, is the right rollout concurrency for 4B AutomationBench on the RTX PRO
  6000: 88% prefix-cache hits, 0 preemptions, 1,626 tokens/s against 25-30%, 109-141 and about 970 at 64. Every run in
  this plan uses 32. Evidence: arm 42 round 8 versus arm 41 rounds 1-7, 2026-12-09.

## Decision Log

- Decision: measure mean reasoning tokens per assistant turn, not per attempt. Rationale: cause 1 above; per-turn
  length separates verbosity from the number of required steps. Date: 2026-12-09.
- Decision: compare only safe successes of the same group; fewer than 2 means no length advantage. Rationale: never
  reward a short failure; failures mostly end by premature self-stop. Date: 2026-12-09.
- Decision: a separate length advantage, A_len = clip(-(x - mean) / max(std, std_floor), -1, 1) over the group's
  safe successes, where x is per-turn reasoning; total token advantage = A_outcome + lambda x w_task x A_len on
  reasoning tokens and A_outcome elsewhere. w_task = safe successes / num_generations. Defaults lambda 0.25, std_floor
  64 tokens. Rationale: cause 2; a fixed weight gives a predictable share (the DDCA and DIET papers decouple and scale
  length credit by group pass rate). The std floor stops near-ties from producing full-size advantages. Date: 2026-12-09.
- Decision: no length credit for an attempt whose per-turn reasoning is below `floor_tokens` (A_len clipped to at most
  0 there). Default: unset; the AutomationBench runs set it to the 25th percentile of checkpoint 10's per-turn reasoning
  over its safe successes. Rationale: fixed-budget compression can permanently harm reasoning on hard tasks (Budget
  Internalization); a floor prevents a collapse toward empty thoughts. Date: 2026-12-09.
- Decision: require the resolved engine (`policy_updates`) and reject on the TRL trainer-bridge path and on veRL.
  Rationale: only the resolved engine builds per-token advantage arrays and has per-turn spans (`_agentic_turns` in
  `integrations/verifiers.py` builds turns only for SAMPO or a policy-update context contract). Date: 2026-12-09.
- Decision: replace `length_bonus` rather than keep both. Rationale: the step bonus is unreleased and measured
  ineffective; AGENTS.md prefers one path. Date: 2026-12-09.
- Decision: keep the harm weight (-0.5 per harmful write, cap 2) and partial credit only when safe. Rationale: harmful
  attempts fell from about 28 to 17-20 per round under the step-bonus run. Date: 2026-12-09.

## Outcomes & Retrospective

(To be written at completion.)

## Context and Orientation

Framework worktree `/home/hammad/projects/worktrees/posttrain-length-bonus`, branch `claude/grpo-length-bonus`
(local, not pushed), at `7618a195` plus this plan. Relevant files:

- `packages/train/src/posttrain/train/profiles.py`: `GRPOSettings`, `GroupLengthBonus` (to be replaced),
  `OutcomeReward`, `RewardComponentBound`.
- `packages/train/src/posttrain/train/catalog_schema.py`: YAML schema and decoding.
- `packages/train/src/posttrain/train/group_rewards.py`: `grpo_algorithm_rewards` (outcome reward and shaping).
- `packages/train/src/posttrain/train/online_rl.py`: `AgenticTurn` (completion span of one assistant turn) and
  `PolicyTurnResult.reasoning_tokens` (the renderer's count of leading thinking tokens of one turn).
- `packages/train/src/posttrain/train/integrations/verifiers.py`: `_agentic_turns` builds turns from the native trace.
- `packages/train/src/posttrain/train/update_credit.py`: `ScalarGroupCreditEstimator.prepare` (resolved GRPO credit:
  group-centred advantage broadcast to every token via `rows.positions`).
- `packages/train/src/posttrain/train/update_telemetry.py`: `collection_metrics`.
- Experiment runner (Milestone 4): workstation `/var/lib/posttrain/qualifications/sdpo-4b-sd-ablation-20261205`,
  staged copies in `next41/`, snapshot and diffs in
  `../automationbench-posttrain/scripts/experiments/grpo-step-reward-20261209/`. Its GRPO term is `pg_sequence` in
  `sdpo_online.py` (one advantage per attempt); `reasoning_lengths` already counts reasoning per turn from the chain.

## Plan of Work

Milestone 1 (measurement). Add `reasoning_tokens: int | None = None` to `AgenticTurn`, validated to lie within the
turn's span, and fill it in `_agentic_turns` from the native trace's per-call usage (`usage.reasoning_tokens`, the
renderer's exact count) matched to each turn in order; leave it None when unavailable. Add to `collection_metrics`,
for GRPO: `train/rl/thinking_per_turn_mean` (all attempts), `.../safe_success_thinking_per_turn_mean`,
`train/rl/turns_per_attempt_mean`. These metrics are useful even without the new reward and are the acceptance
measures.

Milestone 2 (settings and function). Replace `GroupLengthBonus` with `LengthAdvantage(eligible: tuple[RewardComponentBound,
...], weight: float = 0.25, std_floor: float = 64.0, floor_tokens: float | None = None, difficulty: Literal["safe_rate",
"none"] = "safe_rate", scope: Literal["reasoning", "all"] = "reasoning", min_eligible: int = 2)`; `GRPOSettings.length_advantage`
replaces `length_bonus`, requires `policy_updates` and `advantage_scaling` `batch` or `none`. Write
`group_rewards.length_advantages(settings, rollouts, group) -> list[float]` returning A_len x weight x w_task per
attempt (0 for ineligible). Unit tests: per-turn (not per-attempt) comparison; shorter-per-turn but more turns still
gets positive A_len; one safe success gives zeros; near-ties within the std floor give small values; floor caps A_len
at 0; w_task scales with safe count; missing per-turn counts on an eligible attempt raise `InvalidRewardEvidence`.

Milestone 3 (integration). In `ScalarGroupCreditEstimator.prepare`, after computing the outcome advantage per row,
build each row's token array as the outcome advantage everywhere plus the length term on reasoning positions only
(positions [turn.completion_start, turn.completion_start + turn.reasoning_tokens) for each turn) when scope is
`reasoning`, or everywhere when `all`. Record the credit recipe id with the length settings digest. Add
`train/rl/length_advantage/push_share` (length mass over total mass), `.../comparable_groups`, and the mean A_len of
attempts below and above the group median. Reject the setting on the trainer-bridge path and on veRL with clear
messages. Update `05-apis.md`, CHANGELOG, and run the ladder.

Milestone 4 (runner A/B, the quickest real evidence). Port the same rule into the experiment runner: per-turn reasoning
from `reasoning_lengths`; `pg_sequence` gains an optional per-position advantage array (outcome advantage everywhere,
plus the length term on reasoning positions). New flags `--online-grpo-length-adv-weight`, `--online-grpo-length-adv-floor`,
`--online-grpo-length-adv-scope`; arm 44 = arm 41's reward with the step bonus off and the length advantage on. Run from
the same CRSD-SFT-120 v2 checkpoint 10, the same 32-task roster (`train32-grpo.json`), 4 attempts, 32 in flight, DFlash-7,
KV 56 GiB, session release, learning rate 3e-5, about 10 updates (about 18 min each at 32 in flight), then the same
held-out evaluation (domain32 s1-s3 + test83 s1) at 32 in flight with a 64 GiB KV cache.

Milestone 5 (Posttrain run). When the 0.5.0 job images exist, a project work package `train/grpo-projected@1` with the
projection (success: native metric `task_completed_correctly`; partial credit: scalar; harm: turn sum of
`manifest_harm_debit` from the manifest-steps scorer; thinking: per-turn counts from Milestone 1), the 4B LoRA r16/32
start variant (checkpoint 10 as a Trackio `peft-adapter` artifact), OLMo 3 settings with active sampling and the
adaptive curriculum, `policy_updates`, and `length_advantage`.

## Concrete Steps

From the framework worktree root:

    UV_SYSTEM_CERTS=1 mise exec uv@0.12.3 -- uv sync --all-packages --locked --python 3.13 --extra verifiers --extra trl
    uv run --no-sync pytest packages/train/tests/test_group_rewards.py -q
    uv run --no-sync pytest packages/train packages/jobs -q -p no:cacheprovider
    uv run --no-sync ruff check . && uv run --no-sync ruff format --check . && uv run --no-sync pyright
    uv run --no-sync lint-imports && git diff --check

For Milestone 4, stage patched runner files into a new `next44/` on the workstation, rebuild `stage-v4/payload.sha256`
as queue v41 did, and launch with `runone7.sh` (`TRAIN_CONCURRENCY=32`, `ROSTER=/stage/train32-grpo.json`,
`TASKS=32`), with a watchdog for the agreed deadline. Never edit `stage-v4/run-sd-ablations.sh` while a container runs
(bash reads it incrementally); copy new versions in only between containers. Match `pkill -f` patterns with a bracket
(`q4[4].sh`) so they cannot match the invoking shell.

## Validation and Acceptance

Unit acceptance: the Milestone 2 tests pass, and a resolved-credit test shows that, in a group of two safe successes
with equal turns and 1,000 versus 1,500 reasoning tokens per turn, only reasoning positions differ between the two
rows' token advantages and their signs favour the shorter attempt.

Run acceptance (Milestone 4 against the step-bonus run, same start, roster and evaluation): per-turn reasoning of safe
successes falls by at least 15% by the last update; turns per attempt and training safe successes stay within noise
(about +/-5 of 128); the length push share stays between 15% and 30%; held-out safe completions and partial credit on
domain32 (3 seeds) and test83 are not below checkpoint 10 beyond the paired-bootstrap interval, with no more tasks with
harm.

## Idempotence and Recovery

Settings without `length_advantage` behave exactly as before. A recovery checkpoint records the settings digest, so a
run cannot resume under a different length rule. On the workstation, checkpoints are written every round; resuming uses
`--online-resume` (fresh AdamW, the EMA teacher rebuilt from the checkpoints).

## Interfaces and Dependencies

    posttrain.train.profiles.LengthAdvantage(eligible, weight=0.25, std_floor=64.0, floor_tokens=None,
                                             difficulty="safe_rate", scope="reasoning", min_eligible=2)
    GRPOSettings.length_advantage: LengthAdvantage | None    # requires policy_updates and a reward projection
    posttrain.train.online_rl.AgenticTurn.reasoning_tokens: int | None
    posttrain.train.group_rewards.length_advantages(settings, rollouts, group) -> list[float]
