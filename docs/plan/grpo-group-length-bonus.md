# GRPO step reward: prefer the shortest safe success in each prompt group

This ExecPlan is a living document. The sections `Progress`, `Surprises & Discoveries`, `Decision Log`, and
`Outcomes & Retrospective` must be kept up to date as work proceeds. It follows `docs/templates/PLAN.md`.

## Purpose / Big Picture

A thinking model trained with reinforcement learning tends to think longer each update. We want a GRPO run whose
reward still puts finishing the task first, but, among attempts that finished the task safely, prefers the one that
thought least. After this change a work package can select, in catalog settings only:

- an *outcome reward*: a weighted sum of named reward components that the environment already reports (for
  AutomationBench: task success, partial credit, and the manifest harm debit), replacing the environment's single
  scalar; and
- a *group length bonus*: within each prompt group (the `num_generations` attempts at one task), the attempts that
  meet stated eligibility bounds (for example success = 1 and harm = 0) are compared by a length component (for
  example the trace's thinking tokens); the shortest eligible attempt, and any eligible attempt within a relative
  margin of it, receive a fixed bonus. Nobody else changes.

The bonus is a *step*: a fixed amount, not a slope, so it is easy to audit. It is computed after the whole group is
collected and before GRPO's group advantages, so it changes which attempts the update pushes toward. You can see it
working in the unit tests (`packages/train/tests/test_group_rewards.py`) and, in a run, in the new metrics
`train/rl/length_bonus/*` (how many groups had at least two eligible attempts, how many attempts got the bonus, and
the mean length of rewarded versus unrewarded eligible attempts).

Terms. *GRPO*: group-relative policy optimization; each attempt's advantage is its reward minus its group's mean,
optionally divided by a spread. *Reward projection*: an existing catalog selection (`selection_type:
reward-projection`, `packages/train/src/posttrain/train/reward_projection.py`) that reads named numeric values from a
retained Verifiers trace (the scalar reward, native metrics, trace fact measures such as `thinking_tokens`, or sums of
per-turn evidence such as a harm debit). *Shaping*: changing an attempt's reward before group statistics; today
`shape_online_reward` in `profiles.py` applies DAPO soft-overlong and truncation penalties one attempt at a time.

## Baseline amendment

`docs/post-training/05-apis.md` says `train.grpo` is environment-only and that "reward weights live in algorithm
settings; reward meanings live on the environment". This change keeps that split: meanings (which trace value is
success, harm, thinking tokens) come from a reward projection; weights, the bonus amount, the margin and the
eligibility bounds are GRPO settings. It adds one public seat: a new standard definition `train/grpo-projected@1`
binds a `reward_projection` seat for `train.grpo`, exactly as `train/sampo-turns@1` does for SAMPO. The amendment
text is added to `05-apis.md` in the same commit as the code. The environment-only task-selection rule is unchanged.

## Progress

- [x] (2026-12-09) Read the GRPO reward path: per-attempt shaping sites in `backends/trl/policy_rollouts.py`
  (resolved active rounds and the trainer bridge), `update_credit.py` (resolved scalar credit), `update_telemetry.py`,
  `integrations/verifiers_async_groups.py`, and the veRL `reward_fields.py`. Confirmed GRPO rollouts carry
  `RewardEvidence` with projected components whenever the bridge has a reward projection.
- [x] (2026-12-09) Confirmed per-attempt thinking tokens exist without new code: the renderer reports each turn's
  `reasoning_tokens`; it becomes `usage.reasoning_tokens` in the trace and the fact measure `thinking_tokens`
  (`packages/environment/src/posttrain/environment/verifiers_evidence.py`), which a projection selects with
  `source: metric, key: thinking_tokens`.
- [x] (2026-12-09) Settings `OutcomeReward`, `GroupLengthBonus`, `RewardComponentBound` (`profiles.py`), catalog schema
  and decoding (`catalog_schema.py`), validation including the `advantage_scaling: group` rejection.
- [x] (2026-12-09) `group_rewards.py` with 15 tests in `packages/train/tests/test_group_rewards.py`.
- [x] (2026-12-09) Used at every GRPO shaping site (resolved active rounds, trainer bridge, resolved scalar credit,
  resolved telemetry, async groups); veRL and multi-process trainer-bridge collection reject it.
- [x] (2026-12-09) `train/grpo-projected@1` with the `reward_projection` seat; the request builder checks that the
  projection supplies every component the settings read.
- [x] (2026-12-09) `train/rl/length_bonus/*` metrics, `05-apis.md` amendment, CHANGELOG.
- [x] (2026-12-09) Validation ladder (worktree synced with `--extra verifiers --extra trl`): ruff, format, pyright 0
  errors, lint-imports 9 kept, `git diff --check`, pytest 2881 passed / 91 skipped.
- [x] (2026-12-10) Ported onto v0.5.0 (`4516b58f`) as branch `claude/grpo-length-bonus-0.5.0`; only `CHANGELOG.md`
  conflicted (entry moved under Unreleased above the 0.5.0 section). Tests: group rewards + jobs 85 passed / 1
  skipped; `packages/train` 1258 passed / 77 skipped; ruff, pyright 0 errors, lint-imports 9 kept, diff check clean.
- [ ] AutomationBench project wiring and the 4B run (project repository `automationbench-posttrain`).

## Surprises & Discoveries

- Observation: in the old AutomationBench payload runner the GRPO thinking penalty (0.2 x mean per-turn excess over
  2,048 tokens) cut the mean reward by only about 0.002, because the 4B model thinks about 1.4k tokens per turn. A
  fixed budget barely fires; a group-relative comparison does not need one.
  Evidence: workstation `sd-ablations-v3/ablation-18/online/round-{1,2,3}/grpo.json`, `mean_length_excess` 0.012-0.014.

- Observation: on v0.5.0 the colocated `request_mode: async` TRL GRPO path applies the bonus in
  `backends/trl/policy_rollouts.py` `rollout_function.<run_rollouts>`: collection goes through
  `TrlAsyncCollectionRuntime.collect` -> `VerifiersEnvironmentRolloutBridge.project_native_episode` -> `_project` (which attaches
  projected `reward_evidence`), then `grpo_algorithm_rewards` shapes the batch. With `policy_updates` selected
  (resolved engine) the same function runs in `update_credit.ScalarGroupCreditEstimator`.
  `integrations/verifiers_async_groups.VerifiersAsyncGroupProducer` also calls it, but no host constructs it and it
  requires `advantage_scaling: group`, which the bonus rejects.
- Observation: the outcome reward is a linear weighted sum, so "partial credit only when no harm" is not expressible;
  the harm cap is expressible only through the environment's own debit cap (AutomationBench
  `turn_rewards.manifest_harm_penalty` / `manifest_harm_cap`, read as a `turn_sum` of `manifest_harm_debit`).

## Decision Log

- Decision: implement the bonus as group-aware reward shaping before advantages, not as a separate advantage term.
  Rationale: every GRPO-family path already computes advantages from shaped rewards; one shaping function keeps
  active sampling, adaptive curriculum classification, credit and telemetry consistent. Date: 2026-12-09.
- Decision: reject `length_bonus` with `advantage_scaling: group`. Rationale: in a group where all attempts succeed,
  the only reward difference is the bonus; dividing by that group's tiny standard deviation turns a 0.1 bonus into an
  advantage of about 1, as large as success versus failure elsewhere. `batch` or `none` keeps it at its real size.
  Date: 2026-12-09.
- Decision: no bonus when fewer than `min_eligible` (default 2) attempts are eligible, and none when every eligible
  attempt falls within the margin. Rationale: the bonus must express a length preference between successes; it must
  never become an extra success reward. Date: 2026-12-09.
- Decision: an eligible attempt whose length component is missing fails the update with `InvalidRewardEvidence`.
  Rationale: silently skipping would turn the experiment into plain GRPO without anyone noticing. Date: 2026-12-09.
- Decision: the adaptive curriculum keeps observing native task rewards. Rationale: its controller requires rewards
  in [0, 1] and measures task difficulty; it already prefers tasks solved sometimes, which are the groups where two
  or more safe successes can be compared. Date: 2026-12-09.
- Decision: veRL and multi-process trainer-bridge collection reject the new settings for now. Rationale: the
  AutomationBench run uses one GPU and TRL; group-complete shaping across ranks needs a gather that no current run
  needs. Date: 2026-12-09.

## Outcomes & Retrospective

(To be written at completion.)

## Context and Orientation

Framework checkout: this worktree, branch `claude/grpo-length-bonus`, based on `6ef4f569` (the commit the
AutomationBench project pins in `../automationbench-posttrain/posttrain.pin`). Files:

- `packages/train/src/posttrain/train/profiles.py`: `GRPOSettings` and `shape_online_reward`.
- `packages/train/src/posttrain/train/catalog_schema.py`: catalog YAML schema and decoding into settings.
- `packages/train/src/posttrain/train/group_rewards.py` (new): `group_length_bonuses` and `grpo_algorithm_rewards`.
- `packages/train/src/posttrain/train/backends/trl/policy_rollouts.py`, `update_credit.py`, `update_telemetry.py`,
  `integrations/verifiers_async_groups.py`: callers.
- `packages/train/src/posttrain/train/verifiers_requests.py` and `packages/jobs/src/posttrain/jobs/definitions.py`:
  request building and the job definition.

## Plan of Work

Add three frozen dataclasses to `profiles.py`. `RewardComponentBound(component, minimum=None, maximum=None)` admits a
value inside inclusive bounds. `OutcomeReward(weights)` holds `(component, weight)` pairs; its value is the weighted
sum of valid components and it raises `InvalidRewardEvidence` when one is missing. `GroupLengthBonus(amount,
length_component, eligible, margin=0.0, min_eligible=2)` validates positive finite amount, `0 <= margin < 1`,
`min_eligible >= 2`, and non-empty bounds. `GRPOSettings` gains `outcome_reward` and `length_bonus` (both default
None) and a `reward_components` property listing every component name they read.

`group_rewards.py` holds `group_length_bonuses(bonus, members)`, where each member is `(eligible, length)`, returning
one bonus per member, and `grpo_algorithm_rewards(settings, rollouts, groups)`, which computes the base reward
(outcome reward or native scalar), applies `shape_online_reward`, then adds bonuses group by group, returning the
rewards and a `LengthBonusSummary`. Every GRPO shaping site calls it with the groups it already knows.

## Validation and Acceptance

From this worktree root:

    uv run pytest packages/train/tests/test_group_rewards.py -q
    uv run pytest packages/train packages/jobs -q
    uv run ruff check . && uv run pyright && uv run lint-imports && git diff --check

Acceptance: the unit tests show that in a group with safe successes of 10k and 14k thinking tokens and two failures,
only the 10k attempt gains the bonus; that a group with one safe success gets no bonus; that ties within the margin
share it; and that a settings file selecting `length_bonus` with `advantage_scaling: group` fails to load.

## Idempotence and Recovery

The change is additive; settings without the new fields behave exactly as before. Recovery checkpoints record the
settings digest, so a run cannot resume under different bonus settings.

## Interfaces and Dependencies

    GRPOSettings.outcome_reward: OutcomeReward | None
    GRPOSettings.length_bonus: GroupLengthBonus | None
    posttrain.train.group_rewards.grpo_algorithm_rewards(settings, rollouts, groups) -> (list[float], LengthBonusSummary)
    standard definition "train/grpo-projected@1": seats model, environment, settings, training, rollout_inference,
    reward_projection
