"""Group-aware GRPO reward shaping: projected outcome rewards and the step length bonus.

Every GRPO-family path computes advantages from shaped rewards. This module is the one
place that turns a complete prompt group of scored rollouts into those rewards:

1. the base reward is the environment scalar, or the settings' weighted sum of
   reward-projection components (`GRPOSettings.outcome_reward`);
2. the per-attempt rules of `shape_online_reward` (DAPO soft overlong, truncation
   penalty) apply unchanged;
3. `GRPOSettings.length_bonus` then adds a fixed bonus to the shortest eligible attempt
   of each group (and to eligible attempts within its relative margin).

Reward meanings stay on the environment: which trace value is success, harm or thinking
tokens is selected by the run's reward projection. Settings without either field give
exactly `shape_online_reward` for every attempt.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from .online_rl import EnvironmentRollout
from .profiles import GroupLengthBonus, GRPOSettings, OutcomeReward, shape_online_reward
from .reward_evidence import InvalidRewardEvidence


@dataclass(slots=True)
class LengthBonusSummary:
    """What the length bonus did to one population of groups (summed over groups)."""

    groups: int = 0
    comparable_groups: int = 0
    rewarded_groups: int = 0
    eligible_attempts: int = 0
    rewarded_attempts: int = 0
    rewarded_lengths: list[float] = field(default_factory=list)
    unrewarded_eligible_lengths: list[float] = field(default_factory=list)

    def add(self, other: LengthBonusSummary) -> None:
        self.groups += other.groups
        self.comparable_groups += other.comparable_groups
        self.rewarded_groups += other.rewarded_groups
        self.eligible_attempts += other.eligible_attempts
        self.rewarded_attempts += other.rewarded_attempts
        self.rewarded_lengths.extend(other.rewarded_lengths)
        self.unrewarded_eligible_lengths.extend(other.unrewarded_eligible_lengths)

    def totals(self) -> tuple[dict[str, float], dict[str, tuple[float, float]]]:
        """Counts to sum and (mean, weight) lengths to average across the batches of one update."""

        def mean(values: list[float]) -> tuple[float, float]:
            return (math.fsum(values) / len(values) if values else 0.0, float(len(values)))

        sums = {
            "train/rl/length_bonus/groups": float(self.groups),
            "train/rl/length_bonus/comparable_groups": float(self.comparable_groups),
            "train/rl/length_bonus/rewarded_groups": float(self.rewarded_groups),
            "train/rl/length_bonus/eligible_attempts": float(self.eligible_attempts),
            "train/rl/length_bonus/rewarded_attempts": float(self.rewarded_attempts),
        }
        means = {
            "train/rl/length_bonus/rewarded_length_mean": mean(self.rewarded_lengths),
            "train/rl/length_bonus/unrewarded_eligible_length_mean": mean(self.unrewarded_eligible_lengths),
        }
        return sums, means

    def metrics(self) -> dict[str, float]:
        """Run metrics under `train/rl/length_bonus/`; lengths are means over attempts (0 when none)."""

        sums, means = self.totals()
        return {**sums, **{name: value for name, (value, _) in means.items()}}


def group_length_bonuses(
    bonus: GroupLengthBonus,
    members: Sequence[tuple[bool, float | None]],
) -> tuple[list[float], LengthBonusSummary]:
    """Bonus per member of one prompt group; each member is (eligible, length).

    A member's length is read only when it is eligible, and an eligible member without a
    finite non-negative length is invalid evidence: skipping it would silently turn the
    run into plain GRPO.
    """

    bonuses = [0.0] * len(members)
    eligible = [index for index, (is_eligible, _) in enumerate(members) if is_eligible]
    summary = LengthBonusSummary(groups=1, eligible_attempts=len(eligible))
    if len(eligible) < bonus.min_eligible:
        return bonuses, summary
    lengths: dict[int, float] = {}
    for index in eligible:
        length = members[index][1]
        if length is None or not math.isfinite(length) or length < 0:
            raise InvalidRewardEvidence(
                f"group length bonus needs a finite non-negative {bonus.length_component!r} for every eligible attempt"
            )
        lengths[index] = float(length)
    summary.comparable_groups = 1
    limit = min(lengths.values()) * (1.0 + bonus.margin)
    winners = [index for index in eligible if lengths[index] <= limit]
    if len(winners) == len(eligible):
        # Every eligible attempt is (near) equally short: no length preference to express,
        # and rewarding all of them would only add an extra success reward.
        summary.unrewarded_eligible_lengths.extend(lengths.values())
        return bonuses, summary
    for index in eligible:
        if index in winners:
            bonuses[index] = bonus.amount
            summary.rewarded_lengths.append(lengths[index])
        else:
            summary.unrewarded_eligible_lengths.append(lengths[index])
    summary.rewarded_groups = 1
    summary.rewarded_attempts = len(winners)
    return bonuses, summary


def outcome_value(outcome: OutcomeReward, rollout: EnvironmentRollout) -> float:
    """Weighted sum of the rollout's projected components."""

    values = _components(rollout, tuple(name for name, _ in outcome.weights), purpose="outcome reward")
    return math.fsum(weight * value for (_, weight), value in zip(outcome.weights, values, strict=True))


def prompt_groups(rollouts: Sequence[EnvironmentRollout]) -> list[list[int]]:
    """Indexes grouped by explicit prompt-group identity, else by task, in first-seen order."""

    groups: dict[str, list[int]] = {}
    for index, rollout in enumerate(rollouts):
        evidence = rollout.reward_evidence
        key = evidence.prompt_group_id if evidence is not None else f"example:{rollout.example_id}"
        groups.setdefault(key, []).append(index)
    return list(groups.values())


def grpo_algorithm_rewards(
    settings: GRPOSettings,
    rollouts: Sequence[EnvironmentRollout],
    groups: Sequence[Sequence[int]] | None = None,
) -> tuple[list[float], LengthBonusSummary]:
    """Shaped GRPO rewards for complete prompt groups, plus what the length bonus did.

    ``groups`` lists rollout indexes per prompt group; when omitted, rollouts are grouped by
    `prompt_groups`. A non-finite native reward (an unscorable attempt) stays non-finite and
    is never eligible for the bonus.
    """

    rewards: list[float] = []
    for rollout in rollouts:
        base = rollout.reward
        if settings.outcome_reward is not None and math.isfinite(base):
            base = outcome_value(settings.outcome_reward, rollout)
        rewards.append(
            shape_online_reward(settings, base, len(rollout.completion_ids), is_truncated=rollout.is_truncated)
        )
    summary = LengthBonusSummary()
    bonus = settings.length_bonus
    if bonus is None:
        return rewards, summary
    selected = [list(group) for group in groups] if groups is not None else prompt_groups(rollouts)
    seen: set[int] = set()
    for group in selected:
        if seen & set(group) or any(not 0 <= index < len(rollouts) for index in group):
            raise InvalidRewardEvidence("length bonus groups must be disjoint rollout indexes")
        seen.update(group)
        members: list[tuple[bool, float | None]] = []
        for index in group:
            rollout = rollouts[index]
            if not math.isfinite(rollout.reward):
                members.append((False, None))
                continue
            values = _components(
                rollout,
                tuple(bound.component for bound in bonus.eligible),
                purpose="length bonus eligibility",
            )
            if all(bound.admits(value) for bound, value in zip(bonus.eligible, values, strict=True)):
                members.append((True, _components(rollout, (bonus.length_component,), purpose="length bonus")[0]))
            else:
                members.append((False, None))
        bonuses, group_summary = group_length_bonuses(bonus, members)
        for index, value in zip(group, bonuses, strict=True):
            rewards[index] += value
        summary.add(group_summary)
    return rewards, summary


def _components(rollout: EnvironmentRollout, names: tuple[str, ...], *, purpose: str) -> tuple[float, ...]:
    evidence = rollout.reward_evidence
    if evidence is None:
        raise InvalidRewardEvidence(
            f"GRPO {purpose} reads reward components, which require a reward projection (train/grpo-projected@1)"
        )
    return evidence.require_components(names)


__all__ = [
    "LengthBonusSummary",
    "group_length_bonuses",
    "grpo_algorithm_rewards",
    "outcome_value",
    "prompt_groups",
]
