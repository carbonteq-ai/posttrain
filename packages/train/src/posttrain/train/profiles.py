"""Algorithm settings: technique and optimization schedule only."""

from __future__ import annotations

import math
import re
from dataclasses import InitVar, dataclass, field
from typing import Literal

from .update_plan import PolicyUpdateSettings

_ID = re.compile(r"^[a-z0-9][a-z0-9._/@:-]*$")


@dataclass(frozen=True, slots=True)
class TrainingRenderer:
    """Renderer selection used by a training binding, not an algorithm."""

    id: str
    model_family: str
    implementation: Literal["qwen3.5", "default"]
    reasoning_mode: str

    def __post_init__(self) -> None:
        if not _ID.fullmatch(self.id) or not self.model_family or not self.reasoning_mode:
            raise ValueError("training renderer identity, family, and reasoning mode are required")


@dataclass(frozen=True, slots=True)
class TrainingLoop:
    max_steps: int
    max_length: int = 512
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.0
    lr_scheduler_type: Literal["linear", "constant", "constant_with_warmup"] = "linear"
    max_grad_norm: float = 1.0
    logging_steps: int = 1
    checkpoint_steps: int = 1
    checkpoint_limit: int = 1
    seed: int = 42
    gradient_checkpointing: bool = True

    def __post_init__(self) -> None:
        counts = (
            self.max_steps,
            self.max_length,
            self.per_device_batch_size,
            self.gradient_accumulation_steps,
            self.logging_steps,
            self.checkpoint_limit,
        )
        if any(value < 1 for value in counts):
            raise ValueError("training loop counts must be positive")
        if self.checkpoint_steps < 0:
            raise ValueError("checkpoint steps must be non-negative")
        if self.learning_rate <= 0 or not 0 <= self.warmup_ratio < 1 or self.max_grad_norm <= 0:
            raise ValueError("invalid training optimization values")


@dataclass(frozen=True, slots=True)
class SFTValidationSettings:
    """Bounded teacher-forced validation performed by the SFT trainer."""

    steps: int
    per_device_batch_size: int | None = None
    on_start: bool = False
    at_end: bool = True

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError("SFT validation steps must be positive")
        if self.per_device_batch_size is not None and self.per_device_batch_size < 1:
            raise ValueError("SFT validation batch size must be positive")


@dataclass(frozen=True, slots=True)
class SFTSettings:
    id: str
    loop: TrainingLoop
    revision: str = "1"
    validation: SFTValidationSettings | None = None

    def __post_init__(self) -> None:
        _validate_settings(self.id, self.revision)


@dataclass(frozen=True, slots=True)
class DPOSettings:
    id: str
    loop: TrainingLoop
    beta: float = 0.1
    loss_kernel: Literal["liger", "torch"] = "torch"
    revision: str = "1"

    def __post_init__(self) -> None:
        _validate_settings(self.id, self.revision)
        if self.beta <= 0:
            raise ValueError("DPO beta must be positive")


@dataclass(frozen=True, slots=True)
class DynamicGroupSampling:
    """Bounded DAPO replacement sampling for reward-constant prompt groups."""

    max_candidate_batches: int = 10

    def __post_init__(self) -> None:
        if self.max_candidate_batches < 1:
            raise ValueError("dynamic sampling max candidate batches must be positive")


@dataclass(frozen=True, slots=True)
class ActiveGroupSampling:
    """Bounded OLMo 3 refill sampling for reward-constant prompt groups.

    Each update reserves ``num_prompts_per_step * max_candidate_batches`` candidate
    prompts. The first round generates the target prompt groups plus ``oversample``
    extra groups; each refill round generates the missing groups plus
    ``oversample_refill``, never more than the first round. Both count prompt groups,
    not rows or episodes, and every round is cut to the remaining reservation. The
    update keeps the first target groups with reward spread in candidate order and
    discards surplus groups, so oversampling trades extra rollouts for fewer serial
    refill rounds without changing how the update is assembled. The first round,
    ``(num_prompts_per_step + oversample) * num_generations`` episodes, is the largest
    concurrent rollout load and must fit the rollout concurrency.

    ``retain`` chooses which groups with reward spread are kept when more finish than
    the update needs: ``first`` keeps candidate order (above); ``learning_signal``
    keeps the groups whose shaped rewards differ most from their group mean (the mean
    absolute deviation, which is the episode advantage magnitude under ``mean``
    normalization), ties in candidate order. Only the resolved policy-update engine
    implements ``learning_signal``.
    """

    max_candidate_batches: int = 10
    oversample: int = 0
    oversample_refill: int = 0
    retain: Literal["first", "learning_signal"] = "first"

    def __post_init__(self) -> None:
        if self.max_candidate_batches < 1:
            raise ValueError("active sampling max candidate batches must be positive")
        if self.retain not in {"first", "learning_signal"}:
            raise ValueError("active sampling retain must be first or learning_signal")
        if self.oversample < 0 or self.oversample_refill < 0:
            raise ValueError("active sampling oversample and oversample_refill must be non-negative prompt groups")

    def largest_round_groups(self, num_prompts_per_step: int) -> int:
        """Prompt groups in the largest generation round: the first, with ``oversample`` extra.

        Refill rounds are capped at the first round's size, so ``oversample_refill``
        never makes a round larger.
        """

        return num_prompts_per_step + self.oversample

    def validate_reservation(self, num_prompts_per_step: int) -> None:
        """Require the candidate reservation to hold the oversampled first round."""

        reserved = num_prompts_per_step * self.max_candidate_batches
        if self.oversample and reserved < num_prompts_per_step + self.oversample:
            raise ValueError(
                f"active sampling oversample {self.oversample} needs {num_prompts_per_step + self.oversample} "
                f"candidate prompts in the first round but each update reserves {reserved} "
                f"({num_prompts_per_step} prompts x {self.max_candidate_batches} max_candidate_batches); "
                "raise max_candidate_batches or lower oversample"
            )


@dataclass(frozen=True, slots=True)
class AdaptiveCurriculum:
    """Select distinct rollout tasks from observed class and task evidence."""

    class_field: str
    policy: Literal["quota", "yield_first"] = "quota"
    class_exploration: float = 0.2
    task_discovery: float = 0.2
    history_groups: int = 4
    seed: int = 42
    exploration_share: float = 0.2
    uncertainty_weight: float = 4.0
    evidence_half_life_steps: float = 20.0
    yield_prior_strength: float = 4.0
    exploration: InitVar[float | None] = None

    def __post_init__(self, exploration: float | None) -> None:
        if not self.class_field or not self.class_field.strip():
            raise ValueError("adaptive curriculum class field is required")
        if self.policy not in {"quota", "yield_first"}:
            raise ValueError("adaptive curriculum policy must be quota or yield_first")
        if self.policy == "yield_first" and (
            exploration is not None or self.class_exploration != 0.2 or self.task_discovery != 0.2
        ):
            raise ValueError("yield_first does not use quota exploration or task discovery settings")
        if self.policy == "quota" and (
            self.exploration_share != 0.2
            or self.uncertainty_weight != 4.0
            or self.evidence_half_life_steps != 20.0
            or self.yield_prior_strength != 4.0
        ):
            raise ValueError("quota policy does not use yield_first exploration settings")
        if exploration is not None:
            if self.class_exploration != 0.2 or self.task_discovery != 0.2:
                raise ValueError("legacy exploration cannot be combined with class exploration or task discovery")
            if not math.isfinite(exploration) or not 0 < exploration <= 1:
                raise ValueError("adaptive curriculum exploration must be in (0, 1]")
            object.__setattr__(self, "class_exploration", exploration)
            object.__setattr__(self, "task_discovery", exploration)
        if not math.isfinite(self.class_exploration) or not 0 < self.class_exploration <= 1:
            raise ValueError("adaptive curriculum class exploration must be in (0, 1]")
        if not math.isfinite(self.task_discovery) or not 0 <= self.task_discovery <= 1:
            raise ValueError("adaptive curriculum task discovery must be in [0, 1]")
        if self.history_groups < 1:
            raise ValueError("adaptive curriculum history groups must be positive")
        if not math.isfinite(self.exploration_share) or not 0 <= self.exploration_share <= 1:
            raise ValueError("adaptive curriculum exploration share must be in [0, 1]")
        if not math.isfinite(self.uncertainty_weight) or self.uncertainty_weight < 0:
            raise ValueError("adaptive curriculum uncertainty weight must be nonnegative")
        if not math.isfinite(self.evidence_half_life_steps) or self.evidence_half_life_steps <= 0:
            raise ValueError("adaptive curriculum evidence half-life must be positive")
        if not math.isfinite(self.yield_prior_strength) or self.yield_prior_strength <= 0:
            raise ValueError("adaptive curriculum yield prior strength must be positive")


@dataclass(frozen=True, slots=True)
class RewardComponentBound:
    """Inclusive bounds on one reward-projection component, such as success >= 1 or harm <= 0."""

    component: str
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if not self.component.strip():
            raise ValueError("reward component bound requires a component name")
        if self.minimum is None and self.maximum is None:
            raise ValueError(f"reward component bound {self.component!r} requires a minimum or a maximum")
        for value in (self.minimum, self.maximum):
            if value is not None and not math.isfinite(value):
                raise ValueError(f"reward component bound {self.component!r} must be finite")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError(f"reward component bound {self.component!r} has minimum above maximum")

    def admits(self, value: float) -> bool:
        return (self.minimum is None or value >= self.minimum) and (self.maximum is None or value <= self.maximum)


@dataclass(frozen=True, slots=True)
class OutcomeReward:
    """GRPO reward as a weighted sum of reward-projection components, replacing the environment scalar.

    Reward meanings stay on the environment (the projection names which trace value is
    success, partial credit or harm); the weights are algorithm settings.

    ``gates`` makes a weighted term conditional: a term counts only when every bound in its
    gate admits the rollout's components (for example partial credit only when
    ``harm_count <= 0``, so an attempt cannot earn credit for work done alongside harm).
    """

    weights: tuple[tuple[str, float], ...]
    gates: tuple[tuple[str, tuple[RewardComponentBound, ...]], ...] = ()

    def __post_init__(self) -> None:
        names = [name for name, _ in self.weights]
        if not names or any(not name.strip() for name in names) or len(set(names)) != len(names):
            raise ValueError("outcome reward requires unique named components")
        gated = [name for name, _ in self.gates]
        if len(set(gated)) != len(gated) or any(name not in names for name in gated):
            raise ValueError("outcome reward gates must name distinct weighted components")
        if any(not bounds for _, bounds in self.gates):
            raise ValueError("outcome reward gate requires at least one bound")
        if any(not math.isfinite(weight) or weight == 0 for _, weight in self.weights):
            raise ValueError("outcome reward weights must be finite and nonzero")

    @property
    def components(self) -> tuple[str, ...]:
        """Every projection component the reward reads: weighted terms, then gate inputs."""

        names = [name for name, _ in self.weights]
        for _, bounds in self.gates:
            names.extend(bound.component for bound in bounds if bound.component not in names)
        return tuple(dict.fromkeys(names))

    def gate_for(self, name: str) -> tuple[RewardComponentBound, ...]:
        return next((bounds for gated, bounds in self.gates if gated == name), ())


@dataclass(frozen=True, slots=True)
class GroupLengthBonus:
    """Step bonus for the shortest eligible attempt in each prompt group.

    After a group is collected, attempts whose reward components satisfy every bound in
    ``eligible`` (for example a safe success) are compared by ``length_component`` (for
    example the trace's thinking tokens). The shortest, and any eligible attempt at most
    ``margin`` (relative) longer, gain ``amount``. Groups with fewer than ``min_eligible``
    eligible attempts, or where every eligible attempt would gain it, are unchanged, so the
    bonus only expresses a length preference between eligible attempts.
    """

    amount: float
    length_component: str
    eligible: tuple[RewardComponentBound, ...]
    margin: float = 0.0
    min_eligible: int = 2

    def __post_init__(self) -> None:
        if not math.isfinite(self.amount) or self.amount <= 0:
            raise ValueError("group length bonus amount must be a finite positive number")
        if not self.length_component.strip():
            raise ValueError("group length bonus requires a length component")
        if not self.eligible:
            raise ValueError("group length bonus requires at least one eligibility bound")
        if not math.isfinite(self.margin) or not 0 <= self.margin < 1:
            raise ValueError("group length bonus margin must be in [0, 1)")
        if self.min_eligible < 2:
            raise ValueError("group length bonus needs at least two eligible attempts to compare")

    @property
    def components(self) -> tuple[str, ...]:
        return (self.length_component, *(bound.component for bound in self.eligible))


@dataclass(frozen=True, slots=True)
class GRPOSettings:
    id: str
    loop: TrainingLoop
    num_prompts_per_step: int = 1
    num_generations: int = 2
    max_prompt_length: int = 256
    max_completion_length: int = 128
    beta: float = 0.0
    importance_sampling_mode: Literal["token_truncate", "token_mask", "sequence_truncate", "sequence_mask"] = (
        "sequence_truncate"
    )
    importance_sampling_clip_min: float | None = 0.1
    importance_sampling_clip_max: float | None = 3.0
    revision: str = "1"
    algorithm: Literal["grpo", "dapo", "olmo3"] = "grpo"
    advantage_scaling: Literal["group", "batch", "none"] = "group"
    clip_epsilon_low: float = 0.2
    clip_epsilon_high: float | None = None
    dynamic_sampling: DynamicGroupSampling | None = None
    active_sampling: ActiveGroupSampling | None = None
    adaptive_curriculum: AdaptiveCurriculum | None = None
    shuffle_prompts: bool = False
    mask_truncated_completions: bool = False
    overlong_buffer_tokens: int | None = None
    overlong_penalty_factor: float = 1.0
    # Subtracted from a truncated rollout's reward before group statistics, so a
    # rollout that hit a length, turn, or context limit ranks below an equally
    # scored rollout that finished. None keeps truncated rollouts at task reward.
    truncation_penalty: float | None = None
    max_admission_attempts: int = 3
    # KL reference when beta > 0: "base" measures distance from the foundation model,
    # "start" from the checkpoint the run started from. They differ only when the run
    # continues a trained adapter (for example `--model-from-run`); a fresh LoRA
    # adapter starts at zero, so both are the base model.
    kl_reference: Literal["base", "start"] = "base"
    policy_updates: PolicyUpdateSettings | None = None
    # Both read components from the run's reward projection (`train/grpo-projected@1`).
    outcome_reward: OutcomeReward | None = None
    length_bonus: GroupLengthBonus | None = None
    # A prompt group whose shaped rewards span less than this (max - min) carries no
    # usable preference: every attempt in it gets advantage 0 instead of having
    # near-equal rewards (for example small partial-credit differences) trained on.
    # 0 keeps every group. Any value above 0 moves advantage construction into
    # Posttrain (`group_rewards.grpo_group_advantages`), which also happens whenever
    # an outcome reward or length bonus is selected.
    min_group_spread: float = 0.0

    def __post_init__(self) -> None:
        _validate_settings(self.id, self.revision)
        if self.num_prompts_per_step < 1 or self.num_generations < 2:
            raise ValueError("GRPO requires positive prompt groups and at least two generations")
        if not math.isfinite(self.min_group_spread) or self.min_group_spread < 0:
            raise ValueError("GRPO min_group_spread must be a finite non-negative number")
        if self.min_group_spread > 0 and (self.algorithm != "grpo" or self.policy_updates is not None):
            raise ValueError("GRPO min_group_spread requires algorithm 'grpo' without policy_updates")
        if self.length_bonus is not None:
            if self.advantage_scaling == "group":
                # In a group of equal outcomes the bonus is the only reward difference;
                # dividing by that group's tiny spread would make it as large as success.
                raise ValueError("a group length bonus requires advantage_scaling 'batch' or 'none', not 'group'")
            if self.length_bonus.min_eligible > self.num_generations:
                raise ValueError("group length bonus min_eligible cannot exceed num_generations")
        expected_batch = self.num_prompts_per_step * self.num_generations
        effective_batch = self.loop.per_device_batch_size * self.loop.gradient_accumulation_steps
        if self.policy_updates is not None:
            self.policy_updates.validate_legacy_loop(
                max_steps=self.loop.max_steps,
                per_device_batch_size=self.loop.per_device_batch_size,
                gradient_accumulation_steps=self.loop.gradient_accumulation_steps,
            )
        elif effective_batch != expected_batch:
            raise ValueError("GRPO effective batch must equal prompts per step times generations")
        if self.max_prompt_length < 1 or self.max_completion_length < 1 or self.beta < 0:
            raise ValueError("invalid GRPO length or KL settings")
        bounds = (self.importance_sampling_clip_min, self.importance_sampling_clip_max)
        if any(value is not None and value <= 0 for value in bounds):
            raise ValueError("importance-sampling bounds must be positive")
        if (
            self.importance_sampling_clip_min is not None
            and self.importance_sampling_clip_max is not None
            and self.importance_sampling_clip_min >= self.importance_sampling_clip_max
        ):
            raise ValueError("importance-sampling minimum must be smaller than maximum")
        clip_high = self.resolved_clip_epsilon_high
        if (
            not math.isfinite(self.clip_epsilon_low)
            or not math.isfinite(clip_high)
            or self.clip_epsilon_low <= 0
            or clip_high <= 0
        ):
            raise ValueError("policy clip epsilons must be finite positive numbers")
        if self.algorithm == "grpo" and clip_high != self.clip_epsilon_low:
            raise ValueError("GRPO requires symmetric policy clipping")
        if self.algorithm == "dapo" and clip_high < self.clip_epsilon_low:
            raise ValueError("DAPO upper clipping epsilon cannot be smaller than its lower epsilon")
        if self.algorithm == "olmo3":
            # The recipe fixes clipping, advantage scaling and importance sampling. A KL
            # penalty to the reference policy (beta) stays selectable and is recorded.
            olmo3_recipe = {
                "advantage_scaling": self.advantage_scaling == "none",
                "clip_epsilon_low": self.clip_epsilon_low == 0.2,
                "clip_epsilon_high": clip_high == 0.272,
                "importance_sampling_mode": self.importance_sampling_mode == "token_truncate",
                "importance_sampling_clip_min": self.importance_sampling_clip_min is None,
                "importance_sampling_clip_max": self.importance_sampling_clip_max == 2.0,
            }
            mismatched = [name for name, matches in olmo3_recipe.items() if not matches]
            if mismatched:
                raise ValueError(f"OLMo 3 GRPO recipe requires fixed settings: {', '.join(mismatched)}")
        if self.advantage_scaling not in {"group", "batch", "none"}:
            raise ValueError("unsupported GRPO advantage scaling")
        if self.dynamic_sampling is not None and self.algorithm != "dapo":
            raise ValueError("dynamic group sampling requires the DAPO algorithm")
        if self.active_sampling is not None and self.algorithm != "olmo3":
            raise ValueError("active group sampling requires the OLMo 3 algorithm")
        if self.algorithm == "olmo3" and self.active_sampling is None:
            raise ValueError("OLMo 3 requires active group sampling")
        if self.active_sampling is not None:
            self.active_sampling.validate_reservation(self.num_prompts_per_step)
            if self.active_sampling.retain != "first" and self.policy_updates is None:
                raise ValueError("learning-signal group retention requires explicit policy_updates")
        if self.overlong_buffer_tokens is not None:
            if self.algorithm != "dapo":
                raise ValueError("soft overlong punishment requires the DAPO algorithm")
            if self.overlong_buffer_tokens < 1 or self.overlong_buffer_tokens >= self.max_completion_length:
                raise ValueError("DAPO overlong buffer must be positive and smaller than the completion limit")
        if not math.isfinite(self.overlong_penalty_factor) or self.overlong_penalty_factor <= 0:
            raise ValueError("DAPO overlong penalty factor must be a finite positive number")
        if self.truncation_penalty is not None:
            if not math.isfinite(self.truncation_penalty) or self.truncation_penalty <= 0:
                raise ValueError("GRPO truncation penalty must be a finite positive number")
            if self.mask_truncated_completions:
                raise ValueError("GRPO truncation penalty has no effect when truncated completions are masked")
        if self.max_admission_attempts < 1:
            raise ValueError("GRPO group admission attempts must be positive")
        if self.kl_reference not in {"base", "start"}:
            raise ValueError("KL reference must be 'base' or 'start'")

    @property
    def resolved_clip_epsilon_high(self) -> float:
        if self.clip_epsilon_high is not None:
            return self.clip_epsilon_high
        if self.algorithm == "dapo":
            return 0.28
        if self.algorithm == "olmo3":
            return 0.272
        return self.clip_epsilon_low

    @property
    def reward_components(self) -> tuple[str, ...]:
        """Reward-projection components the outcome reward and length bonus read, in order, unique."""

        names: list[str] = []
        if self.outcome_reward is not None:
            names.extend(self.outcome_reward.components)
        if self.length_bonus is not None:
            names.extend(self.length_bonus.components)
        return tuple(dict.fromkeys(names))

    @property
    def posttrain_advantages(self) -> bool:
        """Whether Posttrain, not the trainer, builds this run's group advantages.

        Projected rewards (outcome reward, length bonus) and the minimum group spread are
        Posttrain semantics, so their advantages are built by `grpo_group_advantages` and
        handed to the trainer as precomputed token advantages. Only the plain `grpo`
        objective without the resolved update engine takes this path.
        """

        projected = self.outcome_reward is not None or self.length_bonus is not None
        return self.algorithm == "grpo" and self.policy_updates is None and (projected or self.min_group_spread > 0)

    @property
    def max_collection_attempts(self) -> int:
        """Maximum bounded trajectory collections for one requested population."""

        candidate_batches = 1
        if self.dynamic_sampling is not None:
            candidate_batches = self.dynamic_sampling.max_candidate_batches
        if self.active_sampling is not None:
            candidate_batches = self.active_sampling.max_candidate_batches
        admission_attempts = 1 if self.active_sampling is not None else self.max_admission_attempts
        return candidate_batches * admission_attempts


@dataclass(frozen=True, slots=True)
class SAMPOSettings:
    """Hierarchical multi-turn policy-optimization settings."""

    id: str
    loop: TrainingLoop
    num_prompts_per_step: int = 1
    num_generations: int = 2
    max_prompt_length: int = 256
    max_completion_length: int = 128
    beta: float = 0.0
    discount_gamma: float = 0.95
    step_advantage_weight: float = 1.0
    # group-relative: a turn that first achieved an environment-verified goal earns the
    # goal's weight times (1 - the share of its group's attempts that achieved the goal),
    # and a turn that caused a harm loses its harm debit, whether or not the turn has an
    # anchor sibling. Requires a reward projection with turn_goal_prefix and turn_harm_key.
    # verified-sign: as group-relative with the goal term scaled by goal_credit_scale, and the
    # turn's verified outcome decides its sign: a turn that first achieved a goal is never
    # negative (max(episode + anchor, 0) + goal), a turn that caused a harm is never positive
    # (min(episode + anchor + goal, 0) - harm); other turns keep episode + anchor.
    goal_credit: Literal["none", "group-relative", "verified-sign"] = "none"
    goal_credit_scale: float = 1.0
    # environment-state: a turn whose exact-observation anchor has no sibling is grouped with
    # the group's other such turns that share its environment state key (goals achieved so
    # far, world state, reads). Requires a reward projection with turn_state_key.
    anchor_fallback: Literal["none", "environment-state"] = "none"
    advantage_normalization: Literal["mean", "mean_std"] = "mean"
    clip_epsilon_low: float = 0.003
    clip_epsilon_high: float = 0.004
    active_sampling: ActiveGroupSampling = field(default_factory=lambda: ActiveGroupSampling(3))
    adaptive_curriculum: AdaptiveCurriculum | None = None
    # Correction for the vLLM sampler/trainer mismatch, separate from SAMPO's
    # sequence-level policy ratio. VORTEX's per-token cap suits long agentic episodes;
    # a whole-sequence product of token ratios compounds over thousands of tokens.
    importance_sampling_mode: Literal["token_truncate", "token_mask", "sequence_truncate", "sequence_mask"] = (
        "token_truncate"
    )
    importance_sampling_clip_min: float | None = None
    importance_sampling_clip_max: float | None = 2.0
    truncation_penalty: float | None = None
    shuffle_prompts: bool = False
    mask_truncated_completions: bool = False
    max_admission_attempts: int = 1
    # KL reference when beta > 0: "base" measures distance from the foundation model,
    # "start" from the checkpoint the run started from. They differ only when the run
    # continues a trained adapter (for example `--model-from-run`); a fresh LoRA
    # adapter starts at zero, so both are the base model.
    kl_reference: Literal["base", "start"] = "base"
    revision: str = "1"
    policy_updates: PolicyUpdateSettings | None = None
    # The episode reward the hierarchical advantages rank, with the same meaning as on
    # GRPOSettings: a weighted (optionally gated) sum of reward-projection components and a
    # step bonus for the shortest eligible attempt per group. Both need `train/sampo-turns@1`.
    outcome_reward: OutcomeReward | None = None
    length_bonus: GroupLengthBonus | None = None
    # The policy ratio of the loss. "sequence" is SAMPO's GSPO-style ratio (one geometric-mean
    # ratio per trajectory); "token" keeps the same hierarchical (GiGPO) advantages with a
    # per-token ratio and clip, i.e. GiGPO's own objective.
    policy_ratio: Literal["sequence", "token"] = "sequence"
    # VORTEX-style refill: keep only prompt groups whose episode rewards differ and generate
    # replacements (bounded by active_sampling). False trains every generated group, as
    # GRPO does: a group of equal episode rewards keeps 0 episode advantage but its
    # anchor-state turn advantages still apply, and no extra candidate prompts are reserved.
    refill_groups: bool = True
    # Which turns are compared with each other. "observation" is GiGPO's anchor: the exact
    # observation (with anchor_fallback). "progress" groups a turn by the task progress it
    # starts from, KnowGPO-style: the manifest goals reached and the harm debit incurred in
    # earlier turns of its attempt. "progress" needs per-turn goal and harm outcomes
    # (reward projection turn_goal_prefix / turn_harm_key, goal_credit "none"); those goal
    # weights and harm debits are then added back into each turn's step reward.
    turn_anchor: Literal["observation", "progress"] = "observation"
    # "return" is GiGPO's turn advantage (discounted return centred in its anchor group).
    # "potential" adds PGPO's potential-guided term: each anchor state's potential is the mean
    # return of the group's turns from it; a turn's transition value r + gamma * potential(next)
    # - potential(current) (0 after the last turn) is centred in its anchor group and weighted
    # by potential_beta * (1 - group success rate) ** potential_alpha.
    # "td" keeps only the transition term: a turn is judged by its own reward plus the change in
    # state value, centred in its anchor group, so the episode outcome (already in the episode
    # advantage) is not counted again through the turn's future return.
    turn_advantage: Literal["return", "potential", "td"] = "return"
    potential_gamma: float = 1.0
    potential_alpha: float = 2.0
    potential_beta: float = 1.0
    # Pseudo-visits pulling a state's value towards the mean return of the group's turns at the
    # same position: a state only one attempt visited otherwise takes that attempt's own return
    # as its value, which re-introduces its outcome. 0 is PGPO's plain mean.
    potential_prior_strength: float = 0.0
    # "non_positive": a turn whose harm debit is positive gets at most 0 turn-level credit, minus
    # its harm debit, even if it also reached a goal. Needs per-turn harm outcomes.
    harm_turn_credit: Literal["net", "non_positive"] = "net"

    def __post_init__(self) -> None:
        _validate_settings(self.id, self.revision)
        if self.num_prompts_per_step < 1 or self.num_generations < 2:
            raise ValueError("SAMPO requires positive prompt groups and at least two generations")
        if self.turn_anchor not in {"observation", "progress"}:
            raise ValueError("SAMPO turn_anchor must be 'observation' or 'progress'")
        if self.turn_advantage not in {"return", "potential", "td"}:
            raise ValueError("SAMPO turn_advantage must be 'return', 'potential' or 'td'")
        if self.harm_turn_credit not in {"net", "non_positive"}:
            raise ValueError("SAMPO harm_turn_credit must be 'net' or 'non_positive'")
        if not math.isfinite(self.potential_prior_strength) or self.potential_prior_strength < 0:
            raise ValueError("SAMPO potential_prior_strength must be finite and non-negative")
        if self.turn_anchor == "progress" and (self.goal_credit != "none" or self.anchor_fallback != "none"):
            raise ValueError("SAMPO progress anchors replace goal credit and the anchor fallback")
        if not 0 < self.potential_gamma <= 1 or not math.isfinite(self.potential_gamma):
            raise ValueError("SAMPO potential_gamma must be in (0, 1]")
        if not all(math.isfinite(value) and value >= 0 for value in (self.potential_alpha, self.potential_beta)):
            raise ValueError("SAMPO potential_alpha and potential_beta must be finite and non-negative")
        if not self.refill_groups and self.policy_updates is not None:
            raise ValueError("SAMPO without group refill requires the trainer-native update path")
        if self.policy_ratio not in {"sequence", "token"}:
            raise ValueError("SAMPO policy_ratio must be 'sequence' or 'token'")
        if self.length_bonus is not None and self.length_bonus.min_eligible > self.num_generations:
            raise ValueError("group length bonus min_eligible cannot exceed num_generations")
        if self.length_bonus is not None and self.advantage_normalization != "mean":
            # Dividing a group of equal outcomes by its tiny spread would make the bonus as large as success.
            raise ValueError("a group length bonus requires SAMPO advantage_normalization 'mean'")
        if not math.isfinite(self.goal_credit_scale) or self.goal_credit_scale <= 0:
            raise ValueError("SAMPO goal_credit_scale must be finite and positive")
        if self.goal_credit == "none" and self.goal_credit_scale != 1.0:
            raise ValueError("SAMPO goal_credit_scale requires goal credit")
        expected_batch = self.num_prompts_per_step * self.num_generations
        effective_batch = self.loop.per_device_batch_size * self.loop.gradient_accumulation_steps
        if self.policy_updates is not None:
            self.policy_updates.validate_legacy_loop(
                max_steps=self.loop.max_steps,
                per_device_batch_size=self.loop.per_device_batch_size,
                gradient_accumulation_steps=self.loop.gradient_accumulation_steps,
            )
        elif effective_batch != expected_batch:
            raise ValueError("SAMPO effective batch must equal prompts per step times generations")
        if self.max_prompt_length < 1 or self.max_completion_length < 1 or self.beta < 0:
            raise ValueError("invalid SAMPO length or KL settings")
        if self.max_prompt_length + self.max_completion_length > self.loop.max_length:
            raise ValueError("SAMPO loop max_length must cover prompt and completion limits")
        values = (
            self.discount_gamma,
            self.step_advantage_weight,
            self.clip_epsilon_low,
            self.clip_epsilon_high,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("SAMPO numeric settings must be finite")
        if not 0 < self.discount_gamma <= 1:
            raise ValueError("SAMPO discount gamma must be in (0, 1]")
        if self.step_advantage_weight < 0:
            raise ValueError("SAMPO step-advantage weight cannot be negative")
        if self.clip_epsilon_low <= 0 or self.clip_epsilon_high <= 0:
            raise ValueError("SAMPO clip epsilons must be positive")
        if self.max_admission_attempts < 1:
            raise ValueError("SAMPO group admission attempts must be positive")
        if self.kl_reference not in {"base", "start"}:
            raise ValueError("KL reference must be 'base' or 'start'")
        self.active_sampling.validate_reservation(self.num_prompts_per_step)
        if self.active_sampling.retain != "first" and self.policy_updates is None:
            raise ValueError("learning-signal group retention requires explicit policy_updates")
        bounds = (self.importance_sampling_clip_min, self.importance_sampling_clip_max)
        if any(value is not None and (not math.isfinite(value) or value <= 0) for value in bounds):
            raise ValueError("SAMPO importance-sampling bounds must be finite and positive")
        if (
            self.importance_sampling_clip_min is not None
            and self.importance_sampling_clip_max is not None
            and self.importance_sampling_clip_min >= self.importance_sampling_clip_max
        ):
            raise ValueError("SAMPO importance-sampling minimum must be smaller than maximum")
        if self.truncation_penalty is not None:
            if not math.isfinite(self.truncation_penalty) or self.truncation_penalty <= 0:
                raise ValueError("SAMPO truncation penalty must be a finite positive number")
            if self.mask_truncated_completions:
                raise ValueError("SAMPO truncation penalty has no effect when truncated completions are masked")

    @property
    def max_collection_attempts(self) -> int:
        """Maximum bounded trajectory collections for one requested population."""

        if not self.refill_groups:
            return self.max_admission_attempts
        return self.active_sampling.max_candidate_batches

    @property
    def refill_sampling(self) -> ActiveGroupSampling | None:
        """The active group sampling in effect: None when refill is off."""

        return self.active_sampling if self.refill_groups else None

    @property
    def reward_components(self) -> tuple[str, ...]:
        """Reward-projection components the outcome reward and length bonus read, in order, unique."""

        names: list[str] = []
        if self.outcome_reward is not None:
            names.extend(self.outcome_reward.components)
        if self.length_bonus is not None:
            names.extend(self.length_bonus.components)
        return tuple(dict.fromkeys(names))


@dataclass(frozen=True, slots=True, kw_only=True)
class _StructuredRLSettings:
    id: str
    loop: TrainingLoop
    num_prompts_per_step: int = 1
    num_generations: int = 2
    max_prompt_length: int = 256
    max_completion_length: int = 128
    beta: float = 0.0
    clip_epsilon_low: float = 0.2
    clip_epsilon_high: float = 0.2
    max_admission_attempts: int = 3
    shuffle_prompts: bool = False
    revision: str = "1"
    policy_updates: PolicyUpdateSettings | None = None

    @property
    def dynamic_sampling(self) -> None:
        return None

    @property
    def mask_truncated_completions(self) -> bool:
        return False

    @property
    def max_collection_attempts(self) -> int:
        """Maximum bounded trajectory collections for one requested population."""

        return self.max_admission_attempts

    def __post_init__(self) -> None:
        _validate_settings(self.id, self.revision)
        counts = (
            self.num_prompts_per_step,
            self.num_generations,
            self.max_prompt_length,
            self.max_completion_length,
            self.max_admission_attempts,
        )
        if any(type(value) is not int or value < 1 for value in counts) or self.num_generations < 2:
            raise ValueError("structured RL requires positive integer limits and at least two generations")
        local_batch = self.loop.per_device_batch_size * self.loop.gradient_accumulation_steps
        if self.policy_updates is not None:
            self.policy_updates.validate_legacy_loop(
                max_steps=self.loop.max_steps,
                per_device_batch_size=self.loop.per_device_batch_size,
                gradient_accumulation_steps=self.loop.gradient_accumulation_steps,
            )
        elif (self.num_prompts_per_step * self.num_generations) % local_batch:
            raise ValueError("structured RL logical batch must be divisible by the per-device accumulation batch")
        if self.max_prompt_length + self.max_completion_length > self.loop.max_length:
            raise ValueError("structured RL loop must cover prompt and completion limits")
        if not math.isfinite(self.beta) or self.beta < 0:
            raise ValueError("KL coefficient must be finite and nonnegative")
        if (
            not 0 < self.clip_epsilon_low < 1
            or not math.isfinite(self.clip_epsilon_high)
            or self.clip_epsilon_high <= 0
        ):
            raise ValueError("invalid token-ratio clipping bounds")


@dataclass(frozen=True, slots=True, kw_only=True)
class GDPOSettings(_StructuredRLSettings):
    """Component-wise group normalization followed by rollout-wise normalization."""

    component_names: tuple[str, ...]
    component_weights: tuple[float, ...]
    epsilon: float = 1e-4
    normalization_population: Literal["rollout"] = "rollout"
    numerical_profile: Literal["gdpo-rollout-sample-std@1"] = "gdpo-rollout-sample-std@1"

    def __post_init__(self) -> None:
        _StructuredRLSettings.__post_init__(self)
        if not self.component_names or len(set(self.component_names)) != len(self.component_names):
            raise ValueError("GDPO requires unique ordered components")
        if any(not name.strip() for name in self.component_names):
            raise ValueError("GDPO component names cannot be empty")
        if (
            len(self.component_names) != len(self.component_weights)
            or not all(math.isfinite(weight) and weight >= 0 for weight in self.component_weights)
            or not any(self.component_weights)
        ):
            raise ValueError("GDPO requires aligned nonnegative component weights with a positive weight")
        if (
            not math.isfinite(self.epsilon)
            or self.epsilon <= 0
            or self.normalization_population != "rollout"
            or self.numerical_profile != "gdpo-rollout-sample-std@1"
        ):
            raise ValueError("GDPO requires positive epsilon and rollout normalization")


@dataclass(frozen=True, slots=True, kw_only=True)
class CAPOSettings(_StructuredRLSettings):
    """Paper-profile direct token-credit optimization with binary outcomes."""

    outcome_component: str = "outcome"
    outcome_weight: float = 2.0
    process_weight: float = 1.0
    epsilon: float = 1e-6
    numerical_profile: Literal["capo-paper-sample-std@1"] = "capo-paper-sample-std@1"

    def __post_init__(self) -> None:
        _StructuredRLSettings.__post_init__(self)
        if not self.outcome_component.strip():
            raise ValueError("CAPO requires an outcome component")
        if not all(math.isfinite(value) for value in (self.outcome_weight, self.process_weight, self.epsilon)):
            raise ValueError("CAPO numerical settings must be finite")
        if not self.outcome_weight > self.process_weight >= 0 or self.epsilon <= 0:
            raise ValueError("CAPO requires outcome-dominant weights and positive epsilon")
        if self.numerical_profile != "capo-paper-sample-std@1":
            raise ValueError("unsupported CAPO numerical profile")


def shape_online_reward(
    settings: GRPOSettings | SAMPOSettings, reward: float, completion_tokens: int, *, is_truncated: bool = False
) -> float:
    """Apply the selected portable DAPO soft overlong punishment and truncation penalty."""

    grpo = settings if isinstance(settings, GRPOSettings) else None
    return shape_rollout_reward(
        reward,
        completion_tokens,
        is_truncated=is_truncated,
        max_completion_tokens=settings.max_completion_length,
        overlong_buffer_tokens=grpo.overlong_buffer_tokens if grpo is not None and grpo.algorithm == "dapo" else None,
        overlong_penalty_factor=grpo.overlong_penalty_factor if grpo is not None else 1.0,
        truncation_penalty=settings.truncation_penalty,
    )


def shape_rollout_reward(
    reward: float,
    completion_tokens: int,
    *,
    is_truncated: bool,
    max_completion_tokens: int,
    overlong_buffer_tokens: int | None,
    overlong_penalty_factor: float,
    truncation_penalty: float | None,
) -> float:
    """The one reward-shaping rule shared by every online-RL backend.

    DAPO's soft overlong punishment applies first when a buffer is selected; the
    truncation penalty is then subtracted from a truncated rollout. Both run
    before group statistics, so they change advantages and group filtering.
    """

    if overlong_buffer_tokens is not None:
        reward = shape_soft_overlong_reward(
            reward,
            completion_tokens,
            max_completion_tokens=max_completion_tokens,
            buffer_tokens=overlong_buffer_tokens,
            penalty_factor=overlong_penalty_factor,
        )
    if is_truncated and truncation_penalty is not None:
        reward -= truncation_penalty
    return reward


def shape_soft_overlong_reward(
    reward: float,
    completion_tokens: int,
    *,
    max_completion_tokens: int,
    buffer_tokens: int,
    penalty_factor: float,
) -> float:
    """Apply a bounded linear penalty over the final completion-token buffer."""

    threshold = max_completion_tokens - buffer_tokens
    excess = min(max(completion_tokens - threshold, 0), buffer_tokens)
    return reward - (excess / buffer_tokens) * penalty_factor


@dataclass(frozen=True, slots=True)
class OnPolicyDistillationSettings:
    """Fully on-policy sampled-token reverse-KL settings."""

    id: str
    loop: TrainingLoop
    temperature: float = 1.0
    num_prompts_per_step: int = 1
    num_generations: int = 1
    max_prompt_length: int = 256
    max_completion_length: int = 128
    revision: str = "1"

    def __post_init__(self) -> None:
        _validate_settings(self.id, self.revision)
        counts = (
            self.num_prompts_per_step,
            self.num_generations,
            self.max_prompt_length,
            self.max_completion_length,
        )
        if any(value < 1 for value in counts) or self.temperature <= 0:
            raise ValueError("on-policy distillation counts and temperature must be positive")
        expected_batch = self.num_prompts_per_step * self.num_generations
        effective_batch = self.loop.per_device_batch_size * self.loop.gradient_accumulation_steps
        if effective_batch != expected_batch:
            raise ValueError("distillation effective batch must equal prompts per step times generations")
        if self.max_prompt_length + self.max_completion_length > self.loop.max_length:
            raise ValueError("distillation loop max_length must cover prompt and completion limits")


SelfDistillationLossTokens = Literal[
    "all", "tail", "reasoning+calls", "calls", "calls+anchor", "calls+anchor+decision", "reasoning+calls+decision"
]


@dataclass(frozen=True, slots=True)
class SelfDistillationSettings:
    """Round-based multi-turn self-distillation (SDPO) settings.

    One round collects ``num_prompts_per_round * num_generations`` fresh episodes from the current student, builds
    a teacher view of each one (``teacher_context``), and trains on them; ``loop.max_steps`` counts rounds. The
    teacher is a second LoRA adapter of the student: an exponential moving average of the student
    (``teacher="ema"``) or the frozen start adapter (``teacher="start"``). The loss is the importance-weighted
    top-k divergence between the student's and the teacher's next-token distributions on the student's own
    sampled tokens (``distillation_alpha`` 1 = reverse KL).

    ``teacher_context`` names the provider of the teacher's privileged view: ``"none"`` (the student's own
    context), ``"outcome"`` (the episode's verified outcome and, when one exists, a successful sibling's final
    answer in the first message), or ``"module:callable"`` for a project-owned provider.

    ``untrained_call_parameters`` names tool-call parameters whose values are left out of the loss (free text such
    as a message body, whose wording the teacher has no better view of); the call's other tokens stay trained.
    """

    id: str
    loop: TrainingLoop
    num_prompts_per_round: int = 1
    num_generations: int = 1
    max_prompt_length: int = 256
    max_completion_length: int = 128
    episodes_per_step: int = 8
    temperature: float = 1.0
    teacher: Literal["ema", "start"] = "ema"
    teacher_update_rate: float = 0.01
    teacher_context: str = "outcome"
    teacher_thinking: Literal["copy", "muted"] = "copy"
    success_threshold: float = 1.0
    loss_tokens: SelfDistillationLossTokens = "all"
    untrained_call_parameters: tuple[str, ...] = ()
    distillation_topk: int = 20
    distillation_alpha: float = 1.0
    importance_ratio_cap: float = 2.0
    loss_chunk_size: int = 1024
    revision: str = "1"

    def __post_init__(self) -> None:
        _validate_settings(self.id, self.revision)
        counts = (
            self.num_prompts_per_round,
            self.num_generations,
            self.max_prompt_length,
            self.max_completion_length,
            self.episodes_per_step,
            self.distillation_topk,
            self.loss_chunk_size,
        )
        if any(value < 1 for value in counts) or self.temperature <= 0:
            raise ValueError("self-distillation counts and temperature must be positive")
        if self.teacher not in ("ema", "start"):
            raise ValueError("self-distillation teacher must be 'ema' or 'start'")
        if not 0 <= self.teacher_update_rate <= 1 or (self.teacher == "start" and self.teacher_update_rate != 0):
            raise ValueError("teacher_update_rate must be in [0, 1], and 0 for the frozen start teacher")
        if self.teacher == "ema" and self.teacher_update_rate == 0:
            raise ValueError("an EMA teacher needs a positive teacher_update_rate; select teacher 'start' instead")
        if self.teacher_context not in ("none", "outcome") and not _PROVIDER.fullmatch(self.teacher_context):
            raise ValueError("teacher_context must be 'none', 'outcome' or 'package.module:callable'")
        if any(not name or name != name.strip() for name in self.untrained_call_parameters) or len(
            set(self.untrained_call_parameters)
        ) != len(self.untrained_call_parameters):
            raise ValueError("untrained_call_parameters must be distinct, non-empty parameter names")
        if self.teacher_thinking == "muted" and self.loss_tokens != "tail":
            raise ValueError("a muted teacher has no thinking to compare: select loss_tokens 'tail'")
        if not 0 <= self.distillation_alpha <= 1 or self.importance_ratio_cap <= 0:
            raise ValueError("distillation_alpha must be in [0, 1] and importance_ratio_cap positive")
        if self.max_prompt_length + self.max_completion_length > self.loop.max_length:
            raise ValueError("self-distillation loop max_length must cover prompt and completion limits")

    @property
    def rounds(self) -> int:
        return self.loop.max_steps

    @property
    def episodes_per_round(self) -> int:
        return self.num_prompts_per_round * self.num_generations


_PROVIDER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*")


def _validate_settings(identifier: str, revision: str) -> None:
    if not _ID.fullmatch(identifier) or not revision:
        raise ValueError("algorithm settings require a stable identity and revision")


QWEN35_RENDERER = TrainingRenderer("qwen3.5-off-v1", "qwen3.5", "qwen3.5", "off")
QWEN35_THINKING_RENDERER = TrainingRenderer("qwen3.5-thinking-v1", "qwen3.5", "qwen3.5", "thinking")
LFM25_RENDERER = TrainingRenderer("lfm2.5-native-v1", "lfm2.5", "default", "native")
GEMMA4_RENDERER = TrainingRenderer("gemma4-off-v1", "gemma4", "default", "off")

QWEN35_SFT_SMOKE = SFTSettings("qwen3.5-2b/sft-smoke-v2", TrainingLoop(max_steps=2))
QWEN35_DPO_SMOKE = DPOSettings(
    "qwen3.5-2b/dpo-smoke-v2",
    TrainingLoop(max_steps=2, max_length=448, learning_rate=1e-4),
)
LFM25_SFT_SMOKE = SFTSettings("lfm2.5-1.2b/sft-smoke-v2", TrainingLoop(max_steps=2))
LFM25_DPO_SMOKE = DPOSettings(
    "lfm2.5-1.2b/dpo-smoke-v2",
    TrainingLoop(max_steps=2, learning_rate=1e-4),
    loss_kernel="liger",
)
QWEN35_GRPO_SMOKE = GRPOSettings(
    "qwen3.5-2b/grpo-smoke-v3",
    TrainingLoop(max_steps=1, per_device_batch_size=2, learning_rate=1e-5),
    max_completion_length=384,
)
QWEN35_GRPO_MTP_SMOKE = GRPOSettings(
    "qwen3.5-2b/grpo-mtp-smoke-v2",
    TrainingLoop(max_steps=1, per_device_batch_size=2, learning_rate=1e-5),
    max_completion_length=512,
)

__all__ = [
    "AdaptiveCurriculum",
    "DPOSettings",
    "DynamicGroupSampling",
    "GRPOSettings",
    "GroupLengthBonus",
    "OutcomeReward",
    "RewardComponentBound",
    "shape_online_reward",
    "shape_rollout_reward",
    "shape_soft_overlong_reward",
    "OnPolicyDistillationSettings",
    "SAMPOSettings",
    "SelfDistillationSettings",
    "LFM25_DPO_SMOKE",
    "LFM25_RENDERER",
    "GEMMA4_RENDERER",
    "LFM25_SFT_SMOKE",
    "QWEN35_DPO_SMOKE",
    "QWEN35_GRPO_MTP_SMOKE",
    "QWEN35_GRPO_SMOKE",
    "QWEN35_RENDERER",
    "QWEN35_THINKING_RENDERER",
    "QWEN35_SFT_SMOKE",
    "TrainingRenderer",
    "SFTSettings",
    "SFTValidationSettings",
    "TrainingLoop",
]
