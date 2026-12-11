"""The GRPO step length bonus and projected outcome reward (docs/plan/grpo-group-length-bonus.md)."""

from __future__ import annotations

import math

import pytest
from posttrain.common import TraceObservation
from posttrain.train.group_rewards import group_length_bonuses, grpo_algorithm_rewards, prompt_groups
from posttrain.train.online_rl import EnvironmentRollout
from posttrain.train.profiles import (
    GroupLengthBonus,
    GRPOSettings,
    OutcomeReward,
    RewardComponentBound,
    TrainingLoop,
)
from posttrain.train.reward_evidence import InvalidRewardEvidence, RewardEvidence, RewardValue

SAFE_SUCCESS = (RewardComponentBound("success", minimum=1.0), RewardComponentBound("harm", maximum=0.0))
BONUS = GroupLengthBonus(amount=0.1, length_component="thinking_tokens", eligible=SAFE_SUCCESS, margin=0.1)


def settings(**overrides: object) -> GRPOSettings:
    values: dict[str, object] = {
        "num_prompts_per_step": 2,
        "num_generations": 4,
        "advantage_scaling": "batch",
        "length_bonus": BONUS,
    }
    values.update(overrides)
    return GRPOSettings(
        "test/length-bonus",
        TrainingLoop(max_steps=1, per_device_batch_size=1, gradient_accumulation_steps=8),
        **values,  # type: ignore[arg-type]
    )


def rollout(
    group: str,
    index: int,
    *,
    success: float,
    harm: float = 0.0,
    thinking: float | None = 1000.0,
    partial: float = 0.5,
    reward: float = 0.5,
) -> EnvironmentRollout:
    identity = f"{group}/{index}"
    components = [
        RewardValue("success", "valid", success),
        RewardValue("harm", "valid", harm),
        RewardValue("partial_credit", "valid", partial),
        RewardValue("thinking_tokens", "failed")
        if thinking is None
        else RewardValue("thinking_tokens", "valid", thinking),
    ]
    evidence = RewardEvidence(group, identity, identity, "0", "projection@1", tuple(components))
    trace = TraceObservation(trace_type="fixture", external_id=identity, payload={})
    return EnvironmentRollout(
        group.split("/")[0], (1,), (2, 3), (-1.0, -1.0), (True, True), reward, False, trace, reward_evidence=evidence
    )


def test_only_the_shortest_safe_success_gains_the_bonus():
    group = [
        rollout("task-a", 0, success=1.0, thinking=10_000),
        rollout("task-a", 1, success=1.0, thinking=14_000),
        rollout("task-a", 2, success=0.0, thinking=2_000),
        rollout("task-a", 3, success=0.0, thinking=3_000),
    ]
    rewards, summary = grpo_algorithm_rewards(settings(), group)
    assert rewards == pytest.approx([0.6, 0.5, 0.5, 0.5])
    assert summary.rewarded_attempts == 1
    assert summary.metrics()["train/rl/length_bonus/rewarded_length_mean"] == 10_000
    assert summary.metrics()["train/rl/length_bonus/unrewarded_eligible_length_mean"] == 14_000


def test_short_failures_and_harmful_successes_are_never_rewarded():
    group = [
        rollout("task-a", 0, success=1.0, thinking=10_000),
        rollout("task-a", 1, success=1.0, harm=1.0, thinking=500),  # harmful: not eligible
        rollout("task-a", 2, success=0.0, thinking=100),  # failed: not eligible
        rollout("task-a", 3, success=1.0, thinking=12_000),
    ]
    rewards, _ = grpo_algorithm_rewards(settings(), group)
    assert rewards == pytest.approx([0.6, 0.5, 0.5, 0.5])


def test_one_safe_success_gets_no_bonus():
    group = [rollout("task-a", 0, success=1.0, thinking=10_000)] + [
        rollout("task-a", index, success=0.0) for index in range(1, 4)
    ]
    rewards, summary = grpo_algorithm_rewards(settings(), group)
    assert rewards == pytest.approx([0.5] * 4)
    assert summary.comparable_groups == 0 and summary.eligible_attempts == 1


def test_near_ties_share_the_bonus_and_full_ties_get_none():
    shared, _ = group_length_bonuses(BONUS, [(True, 1000.0), (True, 1090.0), (True, 2000.0), (False, None)])
    assert shared == [0.1, 0.1, 0.0, 0.0]
    tied, summary = group_length_bonuses(BONUS, [(True, 1000.0), (True, 1050.0), (False, None), (False, None)])
    assert tied == [0.0] * 4
    assert summary.comparable_groups == 1 and summary.rewarded_groups == 0


def test_groups_are_judged_separately():
    rollouts = [
        rollout("task-a", 0, success=1.0, thinking=9_000),
        rollout("task-b", 0, success=1.0, thinking=1_000),
        rollout("task-a", 1, success=1.0, thinking=20_000),
        rollout("task-b", 1, success=1.0, thinking=5_000),
    ]
    assert prompt_groups(rollouts) == [[0, 2], [1, 3]]
    rewards, summary = grpo_algorithm_rewards(settings(), rollouts)
    # Task a's shortest thought longer than task b's longest, yet it still wins its own group.
    assert rewards == pytest.approx([0.6, 0.6, 0.5, 0.5])
    assert summary.rewarded_groups == 2


def test_missing_length_on_an_eligible_attempt_fails_loudly():
    group = [rollout("task-a", 0, success=1.0, thinking=None), rollout("task-a", 1, success=1.0)]
    with pytest.raises(InvalidRewardEvidence, match="thinking_tokens"):
        grpo_algorithm_rewards(settings(), group)


def test_unscorable_attempt_stays_unscorable_and_ineligible():
    group = [
        rollout("task-a", 0, success=1.0, thinking=1_000, reward=math.nan),
        rollout("task-a", 1, success=1.0, thinking=5_000),
        rollout("task-a", 2, success=1.0, thinking=6_000),
    ]
    rewards, _ = grpo_algorithm_rewards(settings(), group)
    assert math.isnan(rewards[0])
    assert rewards[1:] == pytest.approx([0.6, 0.5])


def test_outcome_reward_replaces_the_scalar_before_the_bonus():
    outcome = OutcomeReward((("success", 1.0), ("partial_credit", 0.5), ("harm", -0.5)))
    group = [
        rollout("task-a", 0, success=1.0, partial=1.0, thinking=3_000),
        rollout("task-a", 1, success=1.0, partial=1.0, thinking=8_000),
        rollout("task-a", 2, success=0.0, partial=0.4, harm=2.0),
        rollout("task-a", 3, success=0.0, partial=0.2),
    ]
    rewards, _ = grpo_algorithm_rewards(settings(outcome_reward=outcome), group)
    assert rewards == pytest.approx([1.6, 1.5, -0.8, 0.1])


def test_without_new_settings_rewards_are_unchanged():
    plain = settings(length_bonus=None, advantage_scaling="group")
    group = [rollout("task-a", index, success=1.0, thinking=1000.0 * (index + 1)) for index in range(4)]
    rewards, summary = grpo_algorithm_rewards(plain, group)
    assert rewards == pytest.approx([0.5] * 4)
    assert summary.groups == 0


def test_settings_reject_group_std_scaling_and_bad_bonus_values():
    with pytest.raises(ValueError, match="advantage_scaling"):
        settings(advantage_scaling="group")
    with pytest.raises(ValueError, match="min_eligible"):
        settings(length_bonus=GroupLengthBonus(0.1, "thinking_tokens", SAFE_SUCCESS, min_eligible=5))
    with pytest.raises(ValueError, match="margin"):
        GroupLengthBonus(0.1, "thinking_tokens", SAFE_SUCCESS, margin=1.0)
    with pytest.raises(ValueError, match="amount"):
        GroupLengthBonus(0.0, "thinking_tokens", SAFE_SUCCESS)
    with pytest.raises(ValueError, match="minimum or a maximum"):
        RewardComponentBound("success")
    with pytest.raises(ValueError, match="nonzero"):
        OutcomeReward((("success", 0.0),))


def test_reward_components_lists_every_projected_name_once():
    outcome = OutcomeReward((("success", 1.0), ("harm", -0.5)))
    assert settings(outcome_reward=outcome).reward_components == ("success", "harm", "thinking_tokens")


def test_missing_projection_is_explained():
    bare = EnvironmentRollout(
        "task-a",
        (1,),
        (2,),
        (-1.0,),
        (True,),
        1.0,
        False,
        TraceObservation(trace_type="fixture", external_id="x", payload={}),
    )
    with pytest.raises(InvalidRewardEvidence, match="train/grpo-projected@1"):
        grpo_algorithm_rewards(settings(), [bare, bare])


def test_catalog_decodes_outcome_reward_and_length_bonus():
    from posttrain.common import CatalogRef
    from posttrain.train.catalog_schema import decode_training_selection

    payload = {
        "selection_type": "grpo-settings",
        "id": "test",
        "revision": "1",
        "loop": {"max_steps": 1, "gradient_accumulation_steps": 8},
        "num_prompts_per_step": 2,
        "num_generations": 4,
        "advantage_scaling": "batch",
        "outcome_reward": {"weights": {"success": 1.0, "partial_credit": 0.5, "harm": -0.5}},
        "length_bonus": {
            "amount": 0.1,
            "length_component": "thinking_tokens",
            "margin": 0.1,
            "eligible": [{"component": "success", "minimum": 1.0}, {"component": "harm", "maximum": 0.0}],
        },
    }
    decoded = decode_training_selection(CatalogRef("training", "test"), payload, {})
    assert isinstance(decoded, GRPOSettings)
    assert decoded.outcome_reward == OutcomeReward((("success", 1.0), ("partial_credit", 0.5), ("harm", -0.5)))
    assert decoded.length_bonus == BONUS
    with pytest.raises(ValueError, match="advantage_scaling"):
        decode_training_selection(CatalogRef("training", "test"), {**payload, "advantage_scaling": "group"}, {})


def test_resolved_collection_metrics_report_the_bonus():
    from posttrain.train.update_telemetry import collection_metrics

    group = [
        rollout("task-a", 0, success=1.0, thinking=4_000),
        rollout("task-a", 1, success=1.0, thinking=9_000),
        rollout("task-a", 2, success=0.0),
        rollout("task-a", 3, success=0.0),
    ]
    values = collection_metrics(settings(), group, credit_estimator_id="grpo")
    assert values["train/rl/length_bonus/rewarded_attempts"] == 1
    assert values["train/rl/length_bonus/rewarded_length_mean"] == 4_000
    assert values["train/rl/reward_mean"] == pytest.approx((0.6 + 0.5 * 3) / 4)
