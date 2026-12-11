"""Episode reward and advantage construction shared by GRPO, SAMPO and GiGPO.

docs/plan/agentic-rl-parity.md: gated outcome terms, Posttrain-built GRPO advantages with a
minimum group spread, the shared episode reward for SAMPO, and SAMPO's token policy ratio
(GiGPO). The reference implementations below are copies of the formulas these replace:
TRL's group advantage (trl/trainer/grpo_trainer.py, sum_then_normalize) and the 9 Dec
experiment runner's reward, step bonus and advantage (sdpo_online.py `episode_reward`,
`step_length_bonuses`, `group_advantages`).
"""

from __future__ import annotations

import math
import random
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest
from posttrain.common import CatalogRef, TraceObservation
from posttrain.train.backends.trl.policy_config import _online_rl_arguments
from posttrain.train.backends.trl.policy_rollouts import _contiguous_groups
from posttrain.train.catalog_schema import decode_training_selection
from posttrain.train.group_rewards import ADVANTAGE_STD_EPSILON, grpo_algorithm_rewards, grpo_group_advantages
from posttrain.train.online_rl import AgenticTurn, EnvironmentRollout
from posttrain.train.profiles import (
    GroupLengthBonus,
    GRPOSettings,
    OutcomeReward,
    RewardComponentBound,
    SAMPOSettings,
    TrainingLoop,
)
from posttrain.train.reward_evidence import RewardEvidence, RewardValue
from posttrain.train.sampo_advantages import compute_sampo_advantages

SAFE = (RewardComponentBound("success", minimum=1.0), RewardComponentBound("harm_count", maximum=0.0))
BONUS = GroupLengthBonus(amount=0.1, length_component="thinking_tokens", eligible=SAFE, margin=0.1)
GATED = OutcomeReward(
    (("success", 1.0), ("partial_credit", 0.5), ("harm_debit", -1.0)),
    gates=(("partial_credit", (RewardComponentBound("harm_count", maximum=0.0),)),),
)


def grpo(**overrides: object) -> GRPOSettings:
    values: dict[str, object] = {
        "num_prompts_per_step": 2,
        "num_generations": 4,
        "advantage_scaling": "none",
        "outcome_reward": GATED,
        "length_bonus": BONUS,
    }
    values.update(overrides)
    return GRPOSettings(
        "test/agentic-grpo",
        TrainingLoop(max_steps=1, per_device_batch_size=1, gradient_accumulation_steps=8),
        **values,  # type: ignore[arg-type]
    )


def sampo(**overrides: object) -> SAMPOSettings:
    values: dict[str, object] = {
        "num_prompts_per_step": 1,
        "num_generations": 4,
        "max_prompt_length": 4,
        "max_completion_length": 4,
        "outcome_reward": GATED,
        "length_bonus": BONUS,
    }
    values.update(overrides)
    return SAMPOSettings(
        "test/agentic-sampo",
        TrainingLoop(max_steps=1, max_length=8, per_device_batch_size=1, gradient_accumulation_steps=4),
        **values,  # type: ignore[arg-type]
    )


def attempt(
    group: str,
    index: int,
    *,
    success: float,
    partial: float,
    harms: int = 0,
    thinking: float = 1000.0,
    reward: float = 0.5,
) -> EnvironmentRollout:
    identity = f"{group}/{index}"
    components = (
        RewardValue("success", "valid", success),
        RewardValue("partial_credit", "valid", partial),
        RewardValue("harm_count", "valid", float(harms)),
        RewardValue("harm_debit", "valid", 0.5 * min(harms, 2)),
        RewardValue("thinking_tokens", "valid", thinking),
    )
    evidence = RewardEvidence(group, identity, identity, "0", "projection@1", components)
    return EnvironmentRollout(
        group,
        (1,),
        (2, 3),
        (-1.0, -1.0),
        (True, True),
        reward,
        False,
        TraceObservation(trace_type="fixture", external_id=identity, payload={}),
        reward_evidence=evidence,
        turns=(AgenticTurn(0, 2, f"{group}:start"),),
    )


# --- reference implementations -------------------------------------------------------


def trl_group_advantages(rewards: list[float], group_size: int, scaling: str) -> list[float]:
    """TRL d0f6fa30 `sum_then_normalize` advantages, in torch, unscorable rows NaN."""

    torch = pytest.importorskip("torch")
    from trl.trainer.utils import nanstd

    values = torch.tensor(rewards, dtype=torch.float64)
    mean = torch.nanmean(values.view(-1, group_size), dim=1).repeat_interleave(group_size, dim=0)
    if scaling in {"group", "none"}:
        std = nanstd(values.view(-1, group_size), dim=1).repeat_interleave(group_size, dim=0)
    else:
        std = nanstd(values).expand_as(values)
    advantages = values - mean
    if scaling != "none":
        advantages = advantages / (std + 1e-4)
    advantages = torch.nan_to_num(advantages, nan=0.0)
    return advantages.tolist()


def old_episode_reward(success: float, partial: float, harms: int) -> float:
    partial = 0.0 if harms else partial
    return success + 0.5 * partial - 0.5 * min(harms, 2)


def old_step_bonuses(members: dict[int, tuple[bool, float]], amount: float = 0.1, margin: float = 0.1) -> dict:
    out = {key: 0.0 for key in members}
    eligible = {key: length for key, (ok, length) in members.items() if ok}
    if len(eligible) < 2:
        return out
    limit = min(eligible.values()) * (1.0 + margin)
    winners = [key for key, length in eligible.items() if length <= limit]
    if len(winners) == len(eligible):
        return out
    for key in winners:
        out[key] = amount
    return out


def old_group_advantages(rewards: list[float], min_spread: float) -> list[float]:
    mean = sum(rewards) / len(rewards)
    std = (sum((value - mean) ** 2 for value in rewards) / len(rewards)) ** 0.5
    if len(rewards) < 2 or std < 1e-6 or max(rewards) - min(rewards) < min_spread:
        return [0.0] * len(rewards)
    return [value - mean for value in rewards]


# --- gated outcome terms ---------------------------------------------------------------


def test_partial_credit_counts_only_on_harm_free_attempts():
    group = [
        attempt("t", 0, success=0.0, partial=0.8),
        attempt("t", 1, success=0.0, partial=0.8, harms=1),
        attempt("t", 2, success=0.0, partial=0.8, harms=3),
        attempt("t", 3, success=1.0, partial=1.0),
    ]
    rewards, _ = grpo_algorithm_rewards(grpo(length_bonus=None), group)
    assert rewards == pytest.approx([0.4, -0.5, -1.0, 1.5])


def test_gates_must_name_weighted_components_and_list_their_inputs():
    with pytest.raises(ValueError, match="gates must name"):
        OutcomeReward((("success", 1.0),), gates=(("partial_credit", SAFE),))
    with pytest.raises(ValueError, match="at least one bound"):
        OutcomeReward((("success", 1.0),), gates=(("success", ()),))
    assert GATED.components == ("success", "partial_credit", "harm_debit", "harm_count")
    assert grpo().reward_components == ("success", "partial_credit", "harm_debit", "harm_count", "thinking_tokens")


# --- Posttrain-built GRPO advantages ---------------------------------------------------


@pytest.mark.parametrize("scaling", ["none", "group", "batch"])
def test_advantages_equal_trls_construction(scaling: str):
    generator = random.Random(7)
    rewards = [generator.choice([0.0, 0.25, 0.5, 1.0, 1.5, 1.6]) for _ in range(32)]
    rewards[5] = math.nan  # an unscorable attempt
    rewards[8:12] = [0.5, 0.5, 0.5, 0.5]  # a zero-spread group
    groups = [list(range(start, start + 4)) for start in range(0, 32, 4)]
    ours, skipped = grpo_group_advantages(rewards, groups, scaling=scaling)
    assert skipped == 0
    # TRL's nanstd helper rounds at about 1e-8; the construction is the same.
    assert ours == pytest.approx(trl_group_advantages(rewards, 4, scaling), rel=1e-6, abs=1e-7)
    assert ours[5] == 0.0


def test_min_spread_zeroes_only_groups_without_a_real_preference():
    rewards = [0.40, 0.42, 0.43, 0.40, 1.5, 0.4, 0.4, 0.4, 1.5, 1.6, 1.5, 1.5]
    groups = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    advantages, skipped = grpo_group_advantages(rewards, groups, scaling="none", min_spread=0.05)
    assert skipped == 1
    assert advantages[:4] == [0.0] * 4
    assert advantages[4:8] == pytest.approx([0.825, -0.275, -0.275, -0.275])
    # A 0.1 length bonus is a real preference and survives a 0.05 threshold.
    assert advantages[8:] == pytest.approx([-0.025, 0.075, -0.025, -0.025])


def test_advantage_groups_must_partition_the_batch():
    with pytest.raises(Exception, match="disjoint"):
        grpo_group_advantages([0.0, 1.0], [[0, 1], [1]], scaling="none")
    with pytest.raises(Exception, match="cover every"):
        grpo_group_advantages([0.0, 1.0, 2.0], [[0, 1]], scaling="none")


def test_rewards_and_advantages_match_the_experiment_runner_on_random_groups():
    """Same rewards, bonus and advantages as the 9 Dec runner for gated, Dr. GRPO, 0.05 spread."""

    generator = random.Random(20261211)
    settings = grpo(min_group_spread=0.05)
    for trial in range(200):
        group = []
        for index in range(4):
            success = float(generator.random() < 0.4)
            partial = 1.0 if success else round(generator.random(), 2)
            harms = generator.choice([0, 0, 0, 1, 2, 3])
            thinking = float(generator.randint(2_000, 12_000))
            group.append(attempt(f"t{trial}", index, success=success, partial=partial, harms=harms, thinking=thinking))
        ours, _ = grpo_algorithm_rewards(settings, group)
        advantages, _ = grpo_group_advantages(ours, [[0, 1, 2, 3]], scaling="none", min_spread=0.05)
        evidence = [
            cast(RewardEvidence, item.reward_evidence).require_components(
                ("success", "partial_credit", "harm_count", "thinking_tokens")
            )
            for item in group
        ]
        base = [old_episode_reward(s, p, int(h)) for s, p, h, _ in evidence]
        bonus = old_step_bonuses({i: (s >= 1 and h == 0, t) for i, (s, _, h, t) in enumerate(evidence)})
        expected = [value + bonus[i] for i, value in enumerate(base)]
        assert ours == pytest.approx(expected), trial
        assert advantages == pytest.approx(old_group_advantages(expected, 0.05)), trial


def test_contiguous_groups_refuse_interleaved_prompt_groups():
    rows = [attempt("a", 0, success=1, partial=1), attempt("b", 0, success=1, partial=1)]
    with pytest.raises(ValueError, match="contiguous"):
        _contiguous_groups(rows, 2)
    assert _contiguous_groups(rows[:1] * 2, 2) == [[0, 1]]


def test_min_spread_is_grpo_only_and_non_negative():
    with pytest.raises(ValueError, match="non-negative"):
        grpo(min_group_spread=-0.1)
    with pytest.raises(ValueError, match="algorithm 'grpo'"):
        grpo(algorithm="dapo", min_group_spread=0.05, length_bonus=None, outcome_reward=None)
    assert grpo().posttrain_advantages
    assert not grpo(outcome_reward=None, length_bonus=None).posttrain_advantages
    assert grpo(outcome_reward=None, length_bonus=None, min_group_spread=0.05).posttrain_advantages


# --- SAMPO / GiGPO share the episode reward -------------------------------------------


def test_sampo_ranks_the_same_shaped_episode_reward_as_grpo():
    group = [
        attempt("t", 0, success=1.0, partial=1.0, thinking=4_000),
        attempt("t", 1, success=1.0, partial=1.0, thinking=9_000),
        attempt("t", 2, success=0.0, partial=0.6, harms=1),
        attempt("t", 3, success=0.0, partial=0.6),
    ]
    sampo_rewards, sampo_bonus = grpo_algorithm_rewards(sampo(), group)
    grpo_rewards, _ = grpo_algorithm_rewards(grpo(), group)
    assert sampo_rewards == pytest.approx(grpo_rewards)
    assert sampo_rewards == pytest.approx([1.6, 1.5, -0.5, 0.3])
    assert sampo_bonus.rewarded_attempts == 1
    shaped = [replace(row, reward=value) for row, value in zip(group, sampo_rewards, strict=True)]
    advantages = compute_sampo_advantages(sampo(), ["t"] * 4, shaped)
    # One turn per attempt from the same start state: the episode and anchor terms both
    # centre the same shaped reward, so each token carries twice its group-centred value.
    mean = sum(sampo_rewards) / 4
    assert [row[0] for row in advantages.token_advantages] == pytest.approx(
        [2 * (value - mean) for value in sampo_rewards]
    )


def test_sampo_reward_settings_are_validated():
    with pytest.raises(ValueError, match="advantage_normalization 'mean'"):
        sampo(advantage_normalization="mean_std")
    with pytest.raises(ValueError, match="policy_ratio"):
        sampo(policy_ratio="episode")
    assert sampo().reward_components[-1] == "thinking_tokens"
    assert sampo(outcome_reward=None, length_bonus=None).reward_components == ()


def _request(settings: Any) -> Any:
    return cast(
        Any,
        SimpleNamespace(
            settings=settings,
            policy=SimpleNamespace(provenance={}, form="foundation"),
            training=SimpleNamespace(backend_options={}),
            inference=SimpleNamespace(backend="transformers@1", sampling={}, engine={}),
        ),
    )


def test_trl_arguments_select_ratio_level_and_advantage_owner(tmp_path):
    gigpo = _online_rl_arguments(
        _request(sampo(policy_ratio="token", clip_epsilon_low=0.2, clip_epsilon_high=0.28)), tmp_path, {}
    )
    assert gigpo["importance_sampling_level"] == "token"
    assert gigpo["use_precomputed_advantages"] is True
    assert _online_rl_arguments(_request(sampo()), tmp_path, {})["importance_sampling_level"] == "sequence"
    projected = _online_rl_arguments(_request(grpo()), tmp_path, {})
    assert projected["use_precomputed_advantages"] is True
    assert projected["importance_sampling_level"] == "token"
    plain = _online_rl_arguments(_request(grpo(outcome_reward=None, length_bonus=None)), tmp_path, {})
    assert plain["use_precomputed_advantages"] is False


def test_catalog_decodes_gates_spread_and_sampo_reward_fields():
    outcome = {
        "weights": {"success": 1.0, "partial_credit": 0.5, "harm_debit": -1.0},
        "gates": {"partial_credit": [{"component": "harm_count", "maximum": 0.0}]},
    }
    bonus = {
        "amount": 0.1,
        "length_component": "thinking_tokens",
        "margin": 0.1,
        "eligible": [{"component": "success", "minimum": 1.0}, {"component": "harm_count", "maximum": 0.0}],
    }
    grpo_payload = {
        "selection_type": "grpo-settings",
        "id": "test",
        "loop": {"max_steps": 1, "gradient_accumulation_steps": 8},
        "num_prompts_per_step": 2,
        "num_generations": 4,
        "advantage_scaling": "none",
        "min_group_spread": 0.05,
        "outcome_reward": outcome,
        "length_bonus": bonus,
    }
    decoded = decode_training_selection(CatalogRef("training", "test"), grpo_payload, {})
    assert isinstance(decoded, GRPOSettings)
    assert decoded.outcome_reward == GATED and decoded.length_bonus == BONUS
    assert decoded.min_group_spread == 0.05
    sampo_payload = {
        "selection_type": "sampo-settings",
        "id": "test",
        "loop": {"max_steps": 1, "max_length": 8, "gradient_accumulation_steps": 4},
        "num_generations": 4,
        "max_prompt_length": 4,
        "max_completion_length": 4,
        "policy_ratio": "token",
        "outcome_reward": outcome,
        "length_bonus": bonus,
    }
    decoded_sampo = decode_training_selection(CatalogRef("training", "test"), sampo_payload, {})
    assert isinstance(decoded_sampo, SAMPOSettings)
    assert decoded_sampo.policy_ratio == "token"
    assert decoded_sampo.outcome_reward == GATED and decoded_sampo.length_bonus == BONUS


def test_default_new_fields_keep_existing_reward_contract_digests():
    from posttrain.train.reward_projection import RewardComponentProjection, RewardProjection
    from posttrain.train.reward_recovery import reward_contract_digest

    projection = RewardProjection("test", "1", (RewardComponentProjection("outcome", "scalar"),))
    bridge = SimpleNamespace(reward_projection=projection)
    base = sampo(outcome_reward=None, length_bonus=None)
    digest = reward_contract_digest(cast(Any, SimpleNamespace(settings=base, bridge=bridge, environment={})))
    explicit = replace(base, policy_ratio="sequence")
    assert digest == reward_contract_digest(
        cast(Any, SimpleNamespace(settings=explicit, bridge=bridge, environment={}))
    )
    gigpo = replace(base, policy_ratio="token")
    assert digest != reward_contract_digest(cast(Any, SimpleNamespace(settings=gigpo, bridge=bridge, environment={})))
    assert ADVANTAGE_STD_EPSILON == 1e-4


def test_sampo_without_refill_trains_every_group_like_grpo(tmp_path):
    settings = sampo(refill_groups=False)
    arguments = _online_rl_arguments(_request(settings), tmp_path, {})
    assert "active_sampling" not in arguments or arguments["active_sampling"] is False
    assert arguments["use_precomputed_advantages"] is True
    assert settings.refill_sampling is None
    assert settings.max_collection_attempts == settings.max_admission_attempts
    assert sampo().refill_sampling is sampo().active_sampling or sampo().refill_sampling == sampo().active_sampling


# --- KnowGPO progress anchors and PGPO potential advantages ---------------------------


def _turned(
    group: str, index: int, reward: float, turns: list[tuple[float, tuple[str, ...], float]], *, success: float
):
    """An attempt with one token per turn: (step reward, goals first reached, harm debit) per turn."""

    from posttrain.train.online_rl import AgenticTurn

    base = attempt(group, index, success=success, partial=success)
    spans = tuple(
        AgenticTurn(
            i,
            i + 1,
            f"{group}/{index}/obs{i}",
            step_reward=r,
            goal_credits=tuple((g, 0.25) for g in goals),
            harm_debit=h,
        )
        for i, (r, goals, h) in enumerate(turns)
    )
    n = len(turns)
    return replace(
        base,
        completion_ids=tuple(range(n)),
        sampling_logprobs=(-1.0,) * n,
        env_mask=(True,) * n,
        turns=spans,
        reward=reward,
    )


def test_progress_anchors_group_turns_by_goals_and_harm_reached_before_them():
    from posttrain.train.sampo_advantages import progress_identities

    a = _turned("t", 0, 1.0, [(0.0, ("g1",), 0.0), (0.0, ("g2",), 0.0), (0.0, (), 0.0)], success=1.0)
    b = _turned("t", 1, 0.0, [(0.0, ("g1",), 0.0), (0.0, (), 0.5), (0.0, (), 0.0)], success=0.0)
    ids = progress_identities([a, b])
    assert ids[0][0] == ids[1][0]  # both start from nothing reached
    assert ids[0][1] == ids[1][1]  # both reached g1 first, by different observations
    assert ids[0][2] != ids[1][2]  # a reached g2; b incurred harm


def test_potential_advantage_matches_a_hand_computed_pgpo_example():
    settings = sampo(
        outcome_reward=None,
        length_bonus=None,
        turn_anchor="progress",
        turn_advantage="potential",
        discount_gamma=1.0,
        potential_alpha=2.0,
        potential_beta=1.0,
    )
    # Two attempts reach g1 on turn 0; then one reaches g2 (success), one fails.
    win = _turned("t", 0, 1.0, [(0.0, ("g1",), 0.0), (1.0, ("g2",), 0.0)], success=1.0)
    lose = _turned("t", 1, 0.0, [(0.0, ("g1",), 0.0), (0.0, (), 0.0)], success=0.0)
    lose2 = _turned("t", 2, 0.0, [(0.0, (), 0.0), (0.0, (), 0.0)], success=0.0)
    lose3 = _turned("t", 3, 0.0, [(0.0, (), 0.0), (0.0, (), 0.0)], success=0.0)
    rows = [win, lose, lose2, lose3]
    result = compute_sampo_advantages(settings, ["t"] * 4, rows)
    # Step rewards with goal weights added back: g1/g2 weigh 0.25 each.
    # win: [0.25, 1.25] returns [1.5, 1.25]; lose: [0.25, 0] returns [0.25, 0]; lose2/3: [0, 0].
    # Start state S0 (nothing reached): returns 1.5, 0.25, 0, 0 -> potential 0.4375.
    # State {g1}: returns 1.25 (win t1), 0 (lose t1) -> potential 0.625.
    # State {} at t1 for lose2/3 equals S0 key (nothing reached, no harm) -> joins S0: returns 0, 0.
    s0 = (1.5 + 0.25 + 0 + 0 + 0 + 0) / 6
    g1 = (1.25 + 0.0) / 2
    deltas_s0 = [0.25 + g1 - s0, 0.25 + g1 - s0, 0 + s0 - s0, 0 + 0 - s0, 0 + s0 - s0, 0 + 0 - s0]
    deltas_g1 = [1.25 + 0 - g1, 0 + 0 - g1]
    weight = 1.0 * (1 - 0.25) ** 2
    mean0 = sum(deltas_s0) / 6
    mean1 = sum(deltas_g1) / 2
    expected = {
        (0, 0): weight * (deltas_s0[0] - mean0),
        (1, 0): weight * (deltas_s0[1] - mean0),
        (2, 0): weight * (deltas_s0[2] - mean0),
        (2, 1): weight * (deltas_s0[3] - mean0),
        (3, 0): weight * (deltas_s0[4] - mean0),
        (3, 1): weight * (deltas_s0[5] - mean0),
        (0, 1): weight * (deltas_g1[0] - mean1),
        (1, 1): weight * (deltas_g1[1] - mean1),
    }
    for (row, turn), value in expected.items():
        assert result.potential_advantages[row][turn] == pytest.approx(value), (row, turn)
    assert result.potential_weights == pytest.approx((weight,))
    # The winning attempt's goal-reaching turn gets more credit than the failing attempt's last turn.
    assert result.potential_advantages[0][1] > result.potential_advantages[1][1]


def test_progress_and_potential_settings_are_validated():
    with pytest.raises(ValueError, match="progress anchors replace"):
        sampo(turn_anchor="progress", anchor_fallback="environment-state")
    with pytest.raises(ValueError, match="turn_advantage"):
        sampo(turn_advantage="critic")
    with pytest.raises(ValueError, match="potential_gamma"):
        sampo(potential_gamma=0.0)


def test_td_turn_credit_does_not_recount_the_shared_start_outcome():
    """All attempts start from the same state: under "return" the first turn's credit repeats the
    outcome; under "td" a first turn that changed nothing gets only its transition value."""

    common = dict(outcome_reward=None, length_bonus=None, turn_anchor="progress", discount_gamma=1.0)
    win = _turned("t", 0, 1.0, [(0.0, (), 0.0), (1.0, ("g1",), 0.0)], success=1.0)
    lose = _turned("t", 1, 0.0, [(0.0, (), 0.0), (0.0, (), 0.0)], success=0.0)
    rows = [win, lose, lose, lose]
    ret = compute_sampo_advantages(sampo(**common, turn_advantage="return"), ["t"] * 4, rows)
    td = compute_sampo_advantages(sampo(**common, turn_advantage="td"), ["t"] * 4, rows)
    episode = [1.0 - 0.25, -0.25, -0.25, -0.25]
    # "return": turn 0 of the winner adds its future return's deviation on top of the episode credit.
    assert ret.token_advantages[0][0] - episode[0] > 0.5
    # "td": the winner's idle first turn moves to the same progress state as the losers' first turns
    # (nothing reached yet), so it differs from them only through the next state's value.
    assert ret.turn_advantages[0][0] > 0 and td.turn_advantages[0][0] == 0.0
    assert abs(td.token_advantages[0][0] - episode[0]) < abs(ret.token_advantages[0][0] - episode[0])
    # The goal-reaching turn of the winner gets positive turn-level credit under both.
    assert td.token_advantages[0][1] > episode[0]


def test_prior_strength_shrinks_singleton_state_values():
    from posttrain.train.sampo_advantages import _state_value

    baseline = {0: 1.0, 1: 0.2}
    single = [(0, 1, 2.0)]
    assert _state_value(single, baseline, 0.0) == 2.0
    assert _state_value(single, baseline, 2.0) == pytest.approx((2.0 + 2.0 * 0.2) / 3)


def test_harm_cap_keeps_a_harmful_turn_at_or_below_minus_its_debit():
    common = dict(
        outcome_reward=None,
        length_bonus=None,
        turn_anchor="progress",
        turn_advantage="td",
        discount_gamma=1.0,
        potential_beta=2.0,
    )
    # A turn that reaches a goal and does harm in the same step, in the best attempt.
    mixed = _turned("t", 0, 1.0, [(1.0, ("g1",), 0.5), (0.0, (), 0.0)], success=1.0)
    other = _turned("t", 1, 0.0, [(0.0, (), 0.0), (0.0, (), 0.0)], success=0.0)
    rows = [mixed, other, other, other]
    net = compute_sampo_advantages(sampo(**common), ["t"] * 4, rows)
    capped = compute_sampo_advantages(sampo(**common, harm_turn_credit="non_positive"), ["t"] * 4, rows)
    episode = 0.75
    assert net.token_advantages[0][0] - episode > -0.5  # net credit can be positive or mild
    assert capped.token_advantages[0][0] - episode <= -0.5 + 1e-12
    assert capped.token_advantages[0][1] == pytest.approx(net.token_advantages[0][1])  # other turns unchanged


def test_turn_credit_share_counts_td_credit():
    common = dict(
        outcome_reward=None,
        length_bonus=None,
        turn_anchor="progress",
        turn_advantage="td",
        discount_gamma=1.0,
        potential_beta=2.0,
    )
    win = _turned("t", 0, 1.0, [(0.0, (), 0.0), (1.0, ("g1",), 0.0)], success=1.0)
    lose = _turned("t", 1, 0.0, [(0.0, (), 0.0), (0.0, (), 0.0)], success=0.0)
    result = compute_sampo_advantages(sampo(**common), ["t"] * 4, [win, lose, lose, lose])
    evidence = result.hierarchy_evidence(1.0)
    assert evidence["train/rl/turn_credit_share"][0] > 0
    assert evidence["train/rl/turn_advantage_abs_mean"][0] > 0
