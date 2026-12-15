# Correct episode rewards and advantages for agentic RL (GRPO, SAMPO, GiGPO)

This ExecPlan is a living document. The sections `Progress`, `Surprises & Discoveries`, `Decision Log`, and `Outcomes & Retrospective` must be kept up to date as work proceeds. It follows `docs/templates/PLAN.md`.

## Purpose / Big Picture

Posttrain trains tool-using agents with reinforcement learning (RL): the model attempts a
task several times, each attempt (an "episode" of many turns) gets a reward, and the update
pushes the model towards attempts that scored better than their siblings. A 10 Dec 2026 run
of Qwen3.5-4B on AutomationBench (a benchmark of business-automation tasks done through
simulated SaaS tools) trained for 8 updates and made the model worse on held-out tasks:
about 10 fewer safe completions per held-out set and more harmful actions. An audit found
that Posttrain, not the model, was at fault in several places. After this plan:

- GRPO, SAMPO and GiGPO all rank the same episode reward: success + 0.5 x partial credit
  (only when the attempt did no harm) - 0.5 x min(harmful writes, 2) + 0.1 for the
  shortest safe success in each group of 4 attempts.
- GRPO's advantages are built by Posttrain, skip groups with no real preference, and
  match TRL's own construction exactly when the new options are off.
- SAMPO (hierarchical episode + turn advantages with a sequence-level ratio) and GiGPO
  (the same advantages with a per-token ratio) can be trained on exactly the same prompts
  and attempts per update as GRPO.

The companion project plan in the AutomationBench project repository
(`docs/plan/automationbench-agentic-rl-parity.md` on branch `claude/agentic-rl-parity-runs`)
runs the experiments: 2-update, 10-task runs of each algorithm, then 10-update, 64-task runs
of the two best.

This plan changes the frozen product baseline narrowly: `docs/post-training/05-apis.md`
gains the gated outcome terms, `GRPOSettings.min_group_spread`, Posttrain-built GRPO
advantages, SAMPO's `outcome_reward` / `length_bonus`, `SAMPOSettings.policy_ratio` and
`SAMPOSettings.refill_groups` (commit after `bc6f6191`).

## Progress

- [x] (2026-12-11) Audit of the 10 Dec run (two read-only audits, every finding re-checked
  against code): harm invisible on 45 of 64 tasks (environment pin), sequence-level
  importance weighting re-weighting half the episodes by 0.1x/3x, harm dropped when turn
  mapping fails, partial credit paid on harmful attempts, no minimum group spread, SAMPO not
  ranking the GRPO reward.
- [x] (2026-12-11) `bc6f6191`: gated outcome terms; `grpo_group_advantages` and
  `GRPOSettings.min_group_spread` / `posttrain_advantages`; SAMPO outcome reward and length
  bonus; `SAMPOSettings.policy_ratio`; default fields kept out of the reward-contract digest.
  New tests `packages/train/tests/test_agentic_rl_rewards.py` (15 passed); full train suite
  passed apart from two legacy-digest tests that rebuild old settings, updated.
- [x] (2026-12-11) `SAMPOSettings.refill_groups` (false trains every generated group), routed
  through `SAMPOSettings.refill_sampling` in the TRL arguments, the task-supply check, rollout
  validation and observations. Baseline amendment in `docs/post-training/05-apis.md`.
- [x] (2026-12-11 02:40) Verifiers bridge projects reward evidence for SAMPO too
  (`integrations/verifiers.py`); before, SAMPO rollouts had none, so the SAMPO outcome reward
  raised InvalidRewardEvidence on the first collection (run bfda060c).
- [x] (2026-12-11 04:30) KnowGPO progress anchors and PGPO potential advantages for SAMPO (user:
  third 64-task experiment): `SAMPOSettings.turn_anchor` ("observation" | "progress") and
  `turn_advantage` ("return" | "potential", with `potential_gamma`, `potential_alpha`,
  `potential_beta`); `sampo_advantages.progress_identities`; tests include a hand-computed PGPO
  example. Train + jobs: 1348 passed, 78 skipped.
- [x] (2026-12-11 05:30) Credit-assignment fixes from an offline audit of recorded attempts:
  `turn_advantage: td` (transition credit only), `potential_prior_strength` (shrink rarely visited
  state values to the position baseline) and `harm_turn_credit: non_positive`. Offline, on 40 recorded
  SAMPO attempts scored with this code: first-turn credit no longer copies the outcome (correlation
  0.80 -> 0.00), do-nothing turns in successful attempts 0.48 -> 0.05, harmful turns negative 92%
  (mean turn-level -0.52), goal turns positive 77%, goal-vs-other gap inside failed attempts +0.29
  (td, beta 2, prior 2). Train + jobs: 1351 passed.
- [x] (2026-12-11 09:00) ROOT CAUSE of both Posttrain regressions: the start adapter never loaded. Posttrain
  builds Qwen3.5 as AutoModelForCausalLM (layers `model.layers.*`); the CRSD-SFT-120 v2 checkpoint-10 adapter
  was trained on the vision-language class (`model.language_model.layers.*`). PEFT only warned ("Found
  missing adapter keys", in the job log of run 50d9453c) and left a fresh LoRA, so the 10 Dec and 11 Dec GRPO
  runs, and every 10-task run, trained the BASE model. Evidence: trained adapters' A matrices differ from
  checkpoint 10's by a relative 1.41 (independent random), B norms 0.33-0.47 growing from 0 against
  checkpoint 10's 1.70. Fix: `load_peft_adapter` translates the language_model segment and refuses any
  adapter weight that does not load (`packages/train/tests/test_trl_adapter_loading.py`).
- [ ] Full validation ladder on the branch; then the experiments in the project plan.

## Surprises & Discoveries

- Observation: the importance-sampling metrics of the 10 Dec run had min = mean = max every
  step (raw 0.76-1.55, corrected 0.51-0.63) and `frac_modified` 0.44-0.52 while the mean
  per-token sampler/trainer log-probability gap was 0.008.
  Evidence: `GRPOSettings.importance_sampling_mode` defaults to `sequence_truncate`
  (`packages/train/src/posttrain/train/profiles.py`); TRL d0f6fa30 `grpo_trainer.py` sums the
  per-token gaps over the episode (6-30k tokens), clamps exp(sum) to [0.1, 3] and multiplies the
  whole episode's loss by it. With per-device batch 1 each micro-batch holds one ratio. The
  update is exactly on-policy (one optimizer step per generation batch, so the PPO ratio is 1),
  so the weight is pure noise. SAMPO's own default (`token_truncate`, cap 2) already avoided it.
- Observation: TRL's group standard deviation differs from an exact float64 computation by
  about 2e-8 relative; parity tests use rel 1e-6.
- Observation: SAMPO's refill raises "active sampling exhausted" (the run stops) when fewer
  groups than the update needs show reward spread, and its candidate reservation exceeded a
  10-task environment; hence `refill_groups`.
- Observation: a negative TRL spread threshold, which would have kept every group, is
  rejected by `GRPOConfig` (`active_sampling_reward_std_epsilon must be ... non-negative`).

- Observation: `train/sampo-turns@1` requires a direct turn reward in the projection, checked only
  at job start (`jobs/definitions.py` run), not by `work-package validate`; and the Verifiers bridge
  withheld projected reward evidence from SAMPO rollouts.
  Evidence: SAMPO launches c5461b38 and bfda060c failed at start-up and at the first collection.

## Decision Log

- Decision: build GRPO advantages in Posttrain for projected rewards and the spread rule,
  with TRL's formula, rather than keep them in the trainer.
  Rationale: the user asked that advantage construction be Posttrain's; the canonical
  framework assigns returns, advantages and normalization to training; it removes the only
  way to express the minimum spread without a fork change. Parity test against TRL's code
  proves existing semantics are unchanged.
  Date/Author: 2026-12-11, Claude.
- Decision: keep TRL's `grpo` loss (per-episode token mean) rather than `dr_grpo`.
  Rationale: the old runner used the same normalization and trained without regression;
  `dr_grpo` divides by 32,768 per episode, which shrinks the update of short episodes'
  tokens relative to it, an untested change. Only the advantage half of Dr. GRPO is used.
  Date/Author: 2026-12-11, Claude.
- Decision: fix the importance weighting in settings (`token_truncate`, no lower bound,
  cap 2.0) instead of adding an "off" mode.
  Rationale: no code or TRL fork release needed; per-token weights stay near 1 (gap 0.008)
  and still guard rare large mismatches.
  Date/Author: 2026-12-11, Claude.
- Decision: keep full-distribution sampling (temperature 1, top_p 1, top_k 0), unlike the old
  runner's top_p 0.95 / top_k 20 / presence 1.5.
  Rationale: TRL's rollout-function path drops the top-k/top-p candidate mask, so a truncated
  sampler would bias every token's sampler/trainer ratio one way.
  Date/Author: 2026-12-11, Claude.
- Decision: GiGPO is SAMPO's hierarchical advantages with a per-token ratio
  (`policy_ratio: token`), not a new operation.
  Rationale: SAMPO already computes GiGPO-style episode + anchor-state advantages
  (`sampo_advantages.compute_sampo_advantages`); GiGPO's objective differs only in the ratio.
  Date/Author: 2026-12-11, Claude.
- Decision: weight decay (old runner 0.01, here 0.0) and asymmetric clipping (inert: the
  PPO ratio is 1 with one update per batch) are left unchanged.
  Date/Author: 2026-12-11, Claude.

- Decision: PGPO's transition value uses the temporal-difference form r_t + gamma * potential(next)
  - potential(current), with potential 0 after the last turn. With PGPO's sparse rewards (r_t = 0 except
  the final reward) this is exactly its Eq. 7 including the terminal case; with our dense per-turn
  rewards it credits the turn's own reward as well as the state it leads to.
  Date/Author: 2026-12-11, Claude.
- Decision: keep the episode advantage alongside PGPO's step terms (PGPO drops it, citing HGPO;
  KnowGPO keeps it with weight 0.7) and centre within groups without dividing by the spread (PGPO and
  KnowGPO standardize). Our episode reward carries success and harm, and dividing tiny spreads would
  inflate noise in 4-attempt groups, as for the length bonus.
  Date/Author: 2026-12-11, Claude.
- Decision: progress anchors key a turn by the manifest goals first reached and the harm debit
  incurred in earlier turns (KnowGPO groups by the knowledge state a step starts from); the goal
  weights and harm debits, reported outside turn_reward by the environment's group_relative channel,
  are added back into each turn's step reward, so the per-turn reward is unchanged and only grouping
  differs.
  Date/Author: 2026-12-11, Claude.

- Observation: GiGPO's return-based turn advantage counts the outcome twice where a turn's anchor
  group is the whole prompt group (every first turn) or where a state is visited once (its value is
  that attempt's own return), and gives large credit to turns that changed nothing in successful
  attempts. Evidence: on the SAMPO 10-task run's 40 recorded attempts, first-turn turn-level credit
  correlated +0.83 with the episode credit, and idle turns in successful attempts carried |0.44|.
  Repeated identical tool calls were 1% of calls, so the inflation is not looping.

## Outcomes & Retrospective

(To be written after the experiments.)

## Context and Orientation

The relevant code lives in `packages/train/src/posttrain/train/`:
`profiles.py` holds the settings dataclasses (`GRPOSettings`, `SAMPOSettings`,
`OutcomeReward`, `GroupLengthBonus`, `RewardComponentBound`); `catalog_schema.py` decodes
them from YAML; `group_rewards.py` turns one prompt group's scored attempts into shaped
rewards (`grpo_algorithm_rewards`) and now advantages (`grpo_group_advantages`);
`sampo_advantages.py` builds SAMPO's hierarchical advantages: an episode advantage (reward
minus group mean) plus, per turn, the discounted return minus the mean over the group's
turns taken from the same observed state ("anchor state"); `backends/trl/policy_rollouts.py`
is the TRL rollout function that collects episodes, shapes rewards and returns
`precomputed_advantages`; `backends/trl/policy_config.py` maps settings to TRL's
`GRPOConfig`; `reward_recovery.py` fingerprints the reward contract so a resumed run cannot
silently change semantics. `packages/jobs/src/posttrain/jobs/definitions.py` checks the
environment can supply the prompts an update reserves.

A "reward projection" (`reward_projection.py`) names which trace values are success,
partial credit, harm count, harm debit and thinking tokens; settings only weight them.

## Plan of Work

Done in `bc6f6191` and the following commit; see Progress. Remaining: the validation ladder
and the project plan's experiments.

## Concrete Steps

From `/home/hammad/projects/worktrees/posttrain-0.5.0-step-reward` (branch
`claude/agentic-rl-parity`):

    uv run ruff check . && uv run ruff format --check .
    uv run pyright packages/train/src packages/jobs/src
    uv run lint-imports
    uv run pytest -q packages/train/tests packages/jobs/tests
    git diff --check

## Validation and Acceptance

`uv run pytest -q packages/train/tests/test_agentic_rl_rewards.py` passes: TRL advantage
parity for none/group/batch scaling; equality with the experiment runner's reward, step bonus
and advantages on 200 random 4-attempt groups; gated partial credit; spread rule; SAMPO and
GRPO computing the same shaped reward; TRL argument mapping for GiGPO and SAMPO without
refill; catalog decoding; unchanged reward-contract digests for default settings. Behaviour
in training is accepted by the project plan's runs.

## Idempotence and Recovery

All changes are additive with defaults equal to prior behaviour; checkpoints written before
keep their reward-contract digest. Revert by dropping the branch commits.

## Artifacts and Notes

    15 passed (test_agentic_rl_rewards.py, before refill_groups); 61 passed (SAMPO, digest and
    new tests after it).

## Interfaces and Dependencies

`OutcomeReward(weights, gates=((name, (RewardComponentBound, ...)), ...))`,
`OutcomeReward.components`, `OutcomeReward.gate_for(name)`;
`group_rewards.grpo_group_advantages(rewards, groups, *, scaling, min_spread=0.0) -> (list[float], skipped_groups)`;
`GRPOSettings.min_group_spread: float = 0.0`, `GRPOSettings.posttrain_advantages`;
`SAMPOSettings.outcome_reward`, `.length_bonus`, `.policy_ratio: Literal["sequence", "token"]`,
`.refill_groups: bool = True`, `.refill_sampling`, `.reward_components`. TRL fork unchanged
(d0f6fa30).
