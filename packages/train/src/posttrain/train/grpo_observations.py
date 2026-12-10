"""Backend-neutral GRPO metric normalization and evidence requirements."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from posttrain.common import EPISODE_ENDINGS, EpisodeEnding, episode_ending

from .profiles import SAMPOSettings
from .requests import CAPORequest, GDPORequest, GRPORequest, SAMPORequest

type GRPOBackendProduct = Literal["trl", "verl"]


# How rollout episodes ended (`posttrain.common.EpisodeEnding`), one count and
# one rate per ending for each update. The trace attribute `episode_ending` is
# the authority; these are its per-update totals.
EPISODE_ENDING_COUNT_METRICS: Mapping[EpisodeEnding, str] = MappingProxyType(
    {ending: f"train/rl/rollouts_ending_{ending}" for ending in EPISODE_ENDINGS}
)
EPISODE_ENDING_RATE_METRICS: Mapping[EpisodeEnding, str] = MappingProxyType(
    {ending: f"train/rl/ending_{ending}_rate" for ending in EPISODE_ENDINGS}
)


def episode_ending_counts(endings: Iterable[object]) -> dict[str, float]:
    """How many of ``endings`` carry each known label (every ending, zeros included).

    Unknown or missing labels are left out; with no known label the result is
    empty, so a run without labelled traces writes nothing.
    """

    counts = Counter(label for value in endings if (label := episode_ending(value)) is not None)
    if not counts:
        return {}
    return {name: float(counts[ending]) for ending, name in EPISODE_ENDING_COUNT_METRICS.items()}


def episode_ending_metrics(endings: Iterable[object]) -> dict[str, float]:
    """Counts and rates of the known ending labels among ``endings``."""

    return episode_ending_rates(episode_ending_counts(endings))


def episode_ending_rates(counts: Mapping[str, float]) -> dict[str, float]:
    """Every ending's count and its share of the labelled rollouts, from summed counts."""

    values = {name: float(counts.get(name, 0.0)) for name in EPISODE_ENDING_COUNT_METRICS.values()}
    total = sum(values.values())
    if total <= 0:
        return {}
    for ending, name in EPISODE_ENDING_COUNT_METRICS.items():
        values[EPISODE_ENDING_RATE_METRICS[ending]] = values[name] / total
    return values


@dataclass(frozen=True, slots=True)
class GRPOObservationFeatures:
    """Resolved feature switches that determine the evidence a GRPO run owes."""

    reference_kl_enabled: bool = False
    clipping_enabled: bool = True
    decoupled_rollout: bool = False
    asynchronous_rollout: bool = False
    speculative_rollout_enabled: bool = False
    """Any drafting method (MTP, DSpark, DFlash, ...): vLLM reports the same speculative counters."""
    quantized_kv_cache: bool = False
    tool_environment: bool = False
    active_sampling_rounds: int = 0
    """Generation rounds one active-sampling update may run (max_candidate_batches; 0 without it).

    Bounds the per-round metrics TRL logs as ``active_sampling/round_<n>_*_groups``."""

    @classmethod
    def from_request(
        cls,
        request: GRPORequest | SAMPORequest | GDPORequest | CAPORequest,
        *,
        tool_environment: bool = False,
    ) -> GRPOObservationFeatures:
        engine = request.inference.engine
        speculative = engine.get("speculative_config")
        kv_cache_dtype = engine.get("kv_cache_dtype")
        inference_product = request.inference.backend.split("@", 1)[0]
        mode = engine.get("mode")
        return cls(
            reference_kl_enabled=request.settings.beta > 0,
            clipping_enabled=True,
            decoupled_rollout=inference_product == "vllm",
            asynchronous_rollout=mode == "async",
            speculative_rollout_enabled=isinstance(speculative, Mapping) and bool(speculative.get("method")),
            quantized_kv_cache=isinstance(kv_cache_dtype, str) and kv_cache_dtype.startswith("turboquant_"),
            tool_environment=tool_environment,
            active_sampling_rounds=_active_sampling_rounds(request),
        )


def _active_sampling_rounds(request: GRPORequest | SAMPORequest | GDPORequest | CAPORequest) -> int:
    settings = request.settings
    active_sampling = (
        settings.refill_sampling if isinstance(settings, SAMPOSettings) else getattr(settings, "active_sampling", None)
    )
    return int(active_sampling.max_candidate_batches) if active_sampling is not None else 0


ACTIVE_SAMPLING_ROUND_KINDS = ("requested", "generated", "retained")
_ACTIVE_SAMPLING_ROUND = re.compile(r"^active_sampling/round_(\d+)_(requested|generated|retained)_groups$")


def active_sampling_round_metric(round_index: int, kind: str) -> str:
    """Canonical name of one active-sampling round's prompt-group count (rounds count from 1)."""

    if round_index < 1 or kind not in ACTIVE_SAMPLING_ROUND_KINDS:
        raise ValueError(f"invalid active-sampling round metric: round {round_index}, {kind!r}")
    return f"train/rl/active_sampling_round_{round_index}_{kind}_groups"


def _active_sampling_round_canonical(name: str, features: GRPOObservationFeatures) -> str | None:
    """Map TRL's per-round group counts, for rounds the run's settings allow."""

    match = _ACTIVE_SAMPLING_ROUND.fullmatch(name)
    if match is None:
        return None
    round_index = int(match.group(1))
    if not 1 <= round_index <= features.active_sampling_rounds:
        return None
    return active_sampling_round_metric(round_index, match.group(2))


@dataclass(frozen=True, slots=True)
class NormalizedGRPOStep:
    """One logical GRPO step after private backend names have been removed."""

    step: int
    metrics: Mapping[str, float]
    attributes: Mapping[str, str]

    def __post_init__(self) -> None:
        if self.step < 0:
            raise ValueError("GRPO logical step cannot be negative")
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))
        object.__setattr__(self, "attributes", MappingProxyType(dict(self.attributes)))


@dataclass(frozen=True, slots=True)
class GRPOEvidenceStatus:
    """Run-level completeness result for the selected GRPO feature set."""

    required: frozenset[str]
    missing: frozenset[str]

    @property
    def complete(self) -> bool:
        return not self.missing


_TRL_METRICS: Mapping[str, str] = MappingProxyType(
    {
        "reward": "train/rl/reward_mean",
        "reward_std": "train/rl/reward_std",
        "frac_reward_zero_std": "train/rl/group_zero_variance_fraction",
        "loss": "train/rl/policy_loss",
        "policy_loss": "train/rl/policy_loss",
        "kl": "train/rl/kl",
        "entropy": "train/rl/entropy",
        "clip_ratio": "train/rl/clip_fraction",
        "clip_ratio/region_mean": "train/rl/clip_fraction",
        "clip_ratio/low_mean": "train/rl/clip_fraction_low",
        "clip_ratio/high_mean": "train/rl/clip_fraction_high",
        "dynamic_sampling/candidate_batches": "train/rl/dynamic_sampling_candidate_batches",
        "dynamic_sampling/retained_fraction": "train/rl/dynamic_sampling_retained_fraction",
        "active_sampling/generation_rounds": "train/rl/active_sampling_generation_rounds",
        "active_sampling/retained_fraction": "train/rl/active_sampling_retained_fraction",
        "active_sampling/generated_rows": "train/rl/active_sampling_generated_rows",
        "active_sampling/candidate_groups_reserved": "train/rl/active_sampling_candidate_groups_reserved",
        "active_sampling/candidate_groups_generated": "train/rl/active_sampling_candidate_groups_generated",
        "active_sampling/candidate_groups_retained": "train/rl/active_sampling_candidate_groups_retained",
        "active_sampling/candidate_groups_unused": "train/rl/active_sampling_candidate_groups_unused",
        "active_sampling/oversampled_groups": "train/rl/active_sampling_oversampled_groups",
        "active_sampling/discarded_groups": "train/rl/active_sampling_discarded_groups",
        "grad_norm": "train/grad_norm",
        "learning_rate": "train/learning_rate",
        "step_time": "train/step_time_seconds",
        "num_tokens": "train/num_tokens",
        "completions/mean_length": "train/rl/completion_tokens_mean",
        "completions/max_length": "train/rl/completion_tokens_max",
        "completions/clipped_ratio": "train/rl/completion_truncation_rate",
        "tools/call_frequency": "train/rl/tool_call_frequency",
        "tools/failure_frequency": "train/rl/tool_failure_frequency",
        "sampling/sampling_logp_difference/mean": "train/rl/sampling_logp_delta_mean",
        "sampling/sampling_logp_difference/max": "train/rl/sampling_logp_delta_max",
        "sampling/sampling_logp_difference/p99": "train/rl/sampling_logp_delta_p99",
        "sampling/sequence_logp_difference/abs_mean": "train/rl/sampling_sequence_logp_delta_abs_mean",
        "sampling/policy_parity_logp_difference/mean": "train/rl/policy_parity_logp_delta_mean",
        "sampling/policy_parity_logp_difference/max": "train/rl/policy_parity_logp_delta_max",
        "sampling/policy_parity_logp_difference/token_count": "train/rl/policy_parity_token_count",
        "sampling/importance_sampling_ratio/mean": "train/rl/importance_sampling_ratio_mean",
        "sampling/importance_sampling_ratio/min": "train/rl/importance_sampling_ratio_min",
        "sampling/importance_sampling_ratio/max": "train/rl/importance_sampling_ratio_max",
        "sampling/importance_sampling_ratio/clamped_fraction": "train/rl/importance_sampling_ratio_clamped_fraction",
        "advantages/mean": "train/rl/advantage_mean",
        "advantages/std": "train/rl/advantage_std",
        "advantages/abs_mean": "train/rl/advantage_abs_mean",
        "advantages/positive_fraction": "train/rl/advantage_positive_fraction",
        "advantages/negative_fraction": "train/rl/advantage_negative_fraction",
        "advantages/zero_fraction": "train/rl/advantage_zero_fraction",
        "advantages/scorable_fraction": "train/rl/advantage_scorable_fraction",
        "advantages/truncated_fraction": "train/rl/advantage_truncated_fraction",
        "group_reward_std/mean": "train/rl/group_reward_std_mean",
        "rollout/spec_num_drafts": "serve/backend/speculative_drafts",
        "rollout/spec_num_draft_tokens": "serve/backend/speculative_draft_tokens",
        "rollout/spec_num_accepted_tokens": "serve/backend/speculative_accepted_tokens",
        "rollout/spec_accept_rate": "serve/backend/speculative_acceptance_rate",
        "rollout/spec_accept_length": "serve/backend/speculative_accepted_length",
        "rollout/kv_cache_capacity_tokens": "serve/backend/kv_cache_capacity_tokens",
        "rollout/kv_cache_peak_usage_ratio": "serve/backend/kv_cache_peak_usage_ratio",
        "rollout/prefix_cache_query_tokens": "serve/backend/prefix_cache_query_tokens",
        "rollout/prefix_cache_hit_tokens": "serve/backend/prefix_cache_hit_tokens",
        "rollout/prefix_cache_hit_rate": "serve/backend/prefix_cache_hit_rate",
    }
)

_VERL_METRICS: Mapping[str, str] = MappingProxyType(
    {
        "critic/rewards/mean": "train/rl/reward_mean",
        "critic/rewards/std": "train/rl/reward_std",
        "actor/pg_loss": "train/rl/policy_loss",
        "actor/policy_loss": "train/rl/policy_loss",
        # KL to the reference policy (the KL loss term). ``actor/ppo_kl`` is PPO's
        # approximate KL to the rollout-time policy, which is 0 for an on-policy
        # single mini-batch update, so it must not stand in for it.
        "actor/kl_loss": "train/rl/kl",
        "actor/entropy": "train/rl/entropy",
        "actor/pg_clipfrac": "train/rl/clip_fraction",
        "actor/grad_norm": "train/grad_norm",
        "actor/loss_scale": "train/loss_scale",
        "actor/optimizer_step_skipped": "train/optimizer_step_skipped",
        "actor/optimizer_steps_skipped": "train/optimizer_steps_skipped",
        "training/rollout_logp_diff_mean": "train/rl/sampling_logp_delta_mean",
        "training/rollout_logp_diff_p99": "train/rl/sampling_logp_delta_p99",
        "training/rollout_logp_diff_max": "train/rl/sampling_logp_delta_max",
        "training/rollout_seq_logp_diff_abs_mean": "train/rl/sampling_sequence_logp_delta_abs_mean",
        "training/rollout_probs_diff_mean": "train/rl/sampling_prob_delta_mean",
        "training/rollout_probs_diff_max": "train/rl/sampling_prob_delta_max",
        "training/rollout_actor_probs_pearson_corr": "train/rl/sampling_prob_pearson_corr",
        "actor/lr": "train/learning_rate",
        "perf/time_per_step": "train/step_time_seconds",
        "perf/total_num_tokens": "train/num_tokens",
        "response_length/total": "train/rl/completion_tokens_total",
        "response_length/mean": "train/rl/completion_tokens_mean",
        "response_length/max": "train/rl/completion_tokens_max",
        "response_length/clip_ratio": "train/rl/completion_truncation_rate",
        "timing_s/gen": "train/rl/time/rollout_seconds",
        "timing_s/reward": "train/rl/time/reward_seconds",
        "timing_s/old_log_prob": "train/rl/time/actor_forward_seconds",
        "timing_s/update_actor": "train/rl/time/actor_update_seconds",
        "timing_s/sync": "train/rl/time/weight_sync_seconds",
        "timing_s/save_checkpoint": "train/rl/time/checkpoint_seconds",
        "training/off_policy/trajectory_staleness/mean": "train/rl/policy_staleness_mean",
        "training/off_policy/trajectory_staleness/max": "train/rl/policy_staleness_max",
        "training/off_policy/trajectory_spans/mean": "train/rl/trajectory_version_span_mean",
        # CarbonTeq veRL round-based active sampling emits TRL post11's names and values.
        "active_sampling/generation_rounds": "train/rl/active_sampling_generation_rounds",
        "active_sampling/retained_fraction": "train/rl/active_sampling_retained_fraction",
        "active_sampling/generated_rows": "train/rl/active_sampling_generated_rows",
        "active_sampling/candidate_groups_reserved": "train/rl/active_sampling_candidate_groups_reserved",
        "active_sampling/candidate_groups_generated": "train/rl/active_sampling_candidate_groups_generated",
        "active_sampling/candidate_groups_retained": "train/rl/active_sampling_candidate_groups_retained",
        "active_sampling/candidate_groups_unused": "train/rl/active_sampling_candidate_groups_unused",
        "active_sampling/oversampled_groups": "train/rl/active_sampling_oversampled_groups",
        "active_sampling/discarded_groups": "train/rl/active_sampling_discarded_groups",
        "sampo/episode_advantage_mean": "train/rl/episode_advantage_mean",
        "sampo/turn_advantage_mean": "train/rl/turn_advantage_mean",
        "sampo/anchor_group_size_mean": "train/rl/anchor_group_size_mean",
        "sampo/sparse_reward_projection_fraction": "train/rl/sparse_reward_projection_fraction",
        "sampo/episode_advantage_abs_mean": "train/rl/episode_advantage_abs_mean",
        "sampo/turn_advantage_abs_mean": "train/rl/turn_advantage_abs_mean",
        "sampo/turn_advantage_informative_fraction": "train/rl/turn_advantage_informative_fraction",
        "sampo/singleton_anchor_fraction": "train/rl/singleton_anchor_fraction",
        "sampo/turn_credit_share": "train/rl/turn_credit_share",
        "rollout/spec_num_verify_steps": "serve/backend/speculative_drafts",
        "rollout/spec_num_draft_tokens": "serve/backend/speculative_draft_tokens",
        "rollout/spec_num_accepted_tokens": "serve/backend/speculative_accepted_tokens",
        "rollout/spec_accept_rate": "serve/backend/speculative_acceptance_rate",
        "rollout/spec_accept_length": "serve/backend/speculative_accepted_length",
    }
)

_CANONICAL_PASSTHROUGH = frozenset(
    {
        "train/rl/loss",
        "train/rl/kl_loss",
        "train/rl/applied_optimizer_updates",
        "train/rl/optimizer_attempts",
        "train/rl/selected_policy_actions",
        "train/rl/selected_kl_actions",
        "train/rl/advantage_nonzero_fraction",
        "train/loss_scale",
        "train/optimizer_step_skipped",
        "train/rl/reward_mean",
        "train/rl/reward_std",
        "train/rl/group_zero_variance_fraction",
        "train/rl/policy_loss",
        "train/rl/kl",
        "train/rl/entropy",
        "train/rl/clip_fraction",
        "train/rl/clip_fraction_low",
        "train/rl/clip_fraction_high",
        "train/rl/policy_log_ratio_abs_mean",
        "train/rl/policy_log_ratio_min",
        "train/rl/policy_log_ratio_max",
        "train/rl/policy_ratio_segments",
        "train/rl/dynamic_sampling_candidate_batches",
        "train/rl/dynamic_sampling_retained_fraction",
        "train/rl/active_sampling_generation_rounds",
        "train/rl/active_sampling_retained_fraction",
        "train/rl/active_sampling_generated_rows",
        "train/grad_norm",
        "train/learning_rate",
        "train/step_time_seconds",
        "train/num_tokens",
        "train/rl/rollouts_attempted",
        "train/rl/rollouts_completed",
        "train/rl/rollouts_failed",
        "train/rl/rollouts_truncated",
        "train/rl/rollouts_unscorable",
        *EPISODE_ENDING_COUNT_METRICS.values(),
        *EPISODE_ENDING_RATE_METRICS.values(),
        "train/rl/completion_tokens_total",
        "train/rl/completion_tokens_mean",
        "train/rl/completion_tokens_max",
        "train/rl/completion_truncation_rate",
        "train/rl/tool_call_frequency",
        "train/rl/tool_failure_frequency",
        "train/rl/sampling_logp_delta_mean",
        "train/rl/sampling_logp_delta_max",
        "train/rl/sampling_logp_delta_p99",
        "train/rl/sampling_sequence_logp_delta_abs_mean",
        "train/rl/policy_parity_logp_delta_mean",
        "train/rl/policy_parity_logp_delta_max",
        "train/rl/policy_parity_token_count",
        "train/rl/importance_sampling_ratio_mean",
        "train/rl/importance_sampling_ratio_min",
        "train/rl/importance_sampling_ratio_max",
        "train/rl/importance_sampling_ratio_clamped_fraction",
        "train/rl/advantage_mean",
        "train/rl/advantage_std",
        "train/rl/advantage_abs_mean",
        "train/rl/advantage_positive_fraction",
        "train/rl/advantage_negative_fraction",
        "train/rl/advantage_zero_fraction",
        "train/rl/advantage_scorable_fraction",
        "train/rl/advantage_truncated_fraction",
        "train/rl/policy_staleness_mean",
        "train/rl/policy_staleness_max",
        "train/rl/trajectory_version_span_mean",
        "train/rl/rollout_tokens_per_second",
        "train/rl/time/rollout_seconds",
        "train/rl/time/reward_seconds",
        "train/rl/time/actor_forward_seconds",
        "train/rl/time/actor_update_seconds",
        "train/rl/actor_processed_tokens",
        "train/rl/actor_tokens_per_second",
        "train/rl/time/weight_sync_seconds",
        "train/rl/time/checkpoint_seconds",
        "train/rl/episode_advantage_mean",
        "train/rl/turn_advantage_mean",
        "train/rl/anchor_group_size_mean",
        "train/rl/sparse_reward_projection_fraction",
        "train/rl/episode_advantage_abs_mean",
        "train/rl/turn_advantage_abs_mean",
        "train/rl/turn_credit_share",
        "train/rl/turn_advantage_informative_fraction",
        "train/rl/singleton_anchor_fraction",
        "serve/backend/speculative_drafts",
        "serve/backend/speculative_draft_tokens",
        "serve/backend/speculative_accepted_tokens",
        "serve/backend/speculative_acceptance_rate",
        "serve/backend/speculative_accepted_length",
        "serve/backend/kv_cache_capacity_tokens",
        "serve/backend/kv_cache_peak_usage_ratio",
        "serve/backend/prefix_cache_query_tokens",
        "serve/backend/prefix_cache_hit_tokens",
        "serve/backend/prefix_cache_hit_rate",
    }
)

_RATIO_METRICS = frozenset(
    {
        "train/rl/advantage_nonzero_fraction",
        "train/rl/group_zero_variance_fraction",
        "train/optimizer_step_skipped",
        "train/rl/clip_fraction",
        "train/rl/clip_fraction_low",
        "train/rl/clip_fraction_high",
        "train/rl/completion_truncation_rate",
        "train/rl/advantage_positive_fraction",
        "train/rl/advantage_negative_fraction",
        "train/rl/advantage_zero_fraction",
        "train/rl/advantage_scorable_fraction",
        "train/rl/advantage_truncated_fraction",
        "train/rl/dynamic_sampling_retained_fraction",
        "train/rl/active_sampling_retained_fraction",
        "train/rl/tool_call_frequency",
        "train/rl/tool_failure_frequency",
        "train/rl/sparse_reward_projection_fraction",
        "train/rl/turn_credit_share",
        "train/rl/turn_advantage_informative_fraction",
        "train/rl/singleton_anchor_fraction",
        "serve/backend/speculative_acceptance_rate",
        "serve/backend/kv_cache_peak_usage_ratio",
        "serve/backend/prefix_cache_hit_rate",
        *EPISODE_ENDING_RATE_METRICS.values(),
    }
)

_NON_NEGATIVE_METRICS = frozenset(
    {
        "train/rl/applied_optimizer_updates",
        "train/rl/optimizer_attempts",
        "train/rl/selected_policy_actions",
        "train/rl/selected_kl_actions",
        "train/loss_scale",
        "train/optimizer_steps_skipped",
        "train/rl/sampling_prob_delta_mean",
        "train/rl/sampling_prob_delta_max",
        "train/rl/sampling_logp_delta_p99",
        "train/rl/sampling_sequence_logp_delta_abs_mean",
        "train/rl/reward_std",
        "train/grad_norm",
        "train/learning_rate",
        "train/step_time_seconds",
        "train/num_tokens",
        "train/rl/rollouts_attempted",
        "train/rl/rollouts_completed",
        "train/rl/rollouts_failed",
        "train/rl/rollouts_truncated",
        "train/rl/rollouts_unscorable",
        *EPISODE_ENDING_COUNT_METRICS.values(),
        "train/rl/dynamic_sampling_candidate_batches",
        "train/rl/active_sampling_generation_rounds",
        "train/rl/active_sampling_generated_rows",
        "train/rl/active_sampling_candidate_groups_reserved",
        "train/rl/active_sampling_candidate_groups_generated",
        "train/rl/active_sampling_candidate_groups_retained",
        "train/rl/active_sampling_candidate_groups_unused",
        "train/rl/active_sampling_oversampled_groups",
        "train/rl/active_sampling_discarded_groups",
        "train/rl/policy_parity_logp_delta_mean",
        "train/rl/policy_parity_logp_delta_max",
        "train/rl/policy_parity_token_count",
        "train/rl/completion_tokens_total",
        "train/rl/completion_tokens_mean",
        "train/rl/completion_tokens_max",
        "train/rl/rollout_tokens_per_second",
        "train/rl/time/rollout_seconds",
        "train/rl/time/reward_seconds",
        "train/rl/time/actor_forward_seconds",
        "train/rl/time/actor_update_seconds",
        "train/rl/actor_processed_tokens",
        "train/rl/actor_tokens_per_second",
        "train/rl/time/weight_sync_seconds",
        "train/rl/time/checkpoint_seconds",
        "serve/backend/speculative_drafts",
        "serve/backend/speculative_draft_tokens",
        "serve/backend/speculative_accepted_tokens",
        "serve/backend/speculative_accepted_length",
        "serve/backend/kv_cache_capacity_tokens",
        "serve/backend/prefix_cache_query_tokens",
        "serve/backend/prefix_cache_hit_tokens",
        "train/rl/anchor_group_size_mean",
        "train/rl/episode_advantage_abs_mean",
        "train/rl/turn_advantage_abs_mean",
    }
)

_MTP_REQUIRED = frozenset(
    {
        "serve/backend/speculative_draft_tokens",
        "serve/backend/speculative_accepted_tokens",
        "serve/backend/speculative_acceptance_rate",
        "serve/backend/speculative_accepted_length",
    }
)

_CORE_REQUIRED = frozenset(
    {
        "train/rl/reward_mean",
        "train/rl/reward_std",
        "train/rl/group_zero_variance_fraction",
        "train/rl/policy_loss",
        "train/rl/entropy",
        "train/grad_norm",
        "train/learning_rate",
        "train/step_time_seconds",
        "train/rl/rollouts_attempted",
        "train/rl/rollouts_completed",
        "train/rl/rollouts_failed",
        "train/rl/rollouts_truncated",
        "train/rl/rollouts_unscorable",
        "train/rl/completion_tokens_mean",
        "train/rl/completion_tokens_max",
        "train/rl/completion_truncation_rate",
        "train/rl/rollout_tokens_per_second",
    }
)


def normalize_grpo_metrics(
    *,
    backend: GRPOBackendProduct,
    step: int,
    native: Mapping[str, object],
    features: GRPOObservationFeatures,
) -> NormalizedGRPOStep:
    """Translate one native trainer record without importing either trainer."""

    if step < 0:
        raise ValueError("GRPO logical step cannot be negative")
    if backend not in {"trl", "verl"}:
        raise ValueError(f"unsupported GRPO observation backend {backend!r}")
    mapping = _TRL_METRICS if backend == "trl" else _VERL_METRICS
    normalized: dict[str, float] = {}
    origins: dict[str, str] = {}
    for name, raw_value in native.items():
        canonical = name if name in _CANONICAL_PASSTHROUGH else mapping.get(name)
        if canonical is None and backend == "trl":
            canonical = _active_sampling_round_canonical(name, features)
        if canonical is None or isinstance(raw_value, bool) or not isinstance(raw_value, int | float):
            continue
        value = float(raw_value)
        if not math.isfinite(value):
            raise ValueError(f"non-finite GRPO metric {name}={value}")
        previous = origins.get(canonical)
        if previous is not None:
            raise ValueError(f"native GRPO metrics {previous!r} and {name!r} both map to {canonical!r}")
        _validate_metric_value(canonical, value)
        normalized[canonical] = value
        origins[canonical] = name

    observed_mtp = _MTP_REQUIRED.intersection(normalized)
    if observed_mtp and observed_mtp != _MTP_REQUIRED:
        missing = ", ".join(sorted(_MTP_REQUIRED - observed_mtp))
        raise ValueError(f"partial MTP evidence; missing {missing}")
    if not features.speculative_rollout_enabled and observed_mtp:
        raise ValueError("speculative decoding metrics were emitted for a run without speculative rollout")

    rollout_seconds = normalized.get("train/rl/time/rollout_seconds")
    completion_tokens = normalized.get("train/rl/completion_tokens_total")
    if (
        "train/rl/rollout_tokens_per_second" not in normalized
        and rollout_seconds is not None
        and rollout_seconds > 0
        and completion_tokens is not None
    ):
        normalized["train/rl/rollout_tokens_per_second"] = completion_tokens / rollout_seconds

    return NormalizedGRPOStep(
        step=step,
        metrics=normalized,
        attributes={"training_backend": backend},
    )


def required_grpo_metrics(features: GRPOObservationFeatures) -> frozenset[str]:
    """Return the metrics that make the selected GRPO run research-readable."""

    required = set(_CORE_REQUIRED)
    if features.reference_kl_enabled:
        required.add("train/rl/kl")
    if features.clipping_enabled:
        required.add("train/rl/clip_fraction")
    if features.decoupled_rollout:
        required.update(
            {
                "train/rl/sampling_logp_delta_mean",
                "train/rl/sampling_logp_delta_max",
                "train/rl/importance_sampling_ratio_mean",
                "train/rl/importance_sampling_ratio_min",
                "train/rl/importance_sampling_ratio_max",
            }
        )
    if features.asynchronous_rollout:
        required.update(
            {
                "train/rl/policy_staleness_mean",
                "train/rl/policy_staleness_max",
                "train/rl/trajectory_version_span_mean",
            }
        )
    if features.speculative_rollout_enabled:
        required.update(_MTP_REQUIRED)
    if features.quantized_kv_cache:
        required.add("serve/backend/kv_cache_peak_usage_ratio")
    if features.tool_environment:
        required.update({"train/rl/tool_call_frequency", "train/rl/tool_failure_frequency"})
    return frozenset(required)


def assess_grpo_evidence(
    observed_metrics: Mapping[str, object] | set[str] | frozenset[str],
    features: GRPOObservationFeatures,
) -> GRPOEvidenceStatus:
    """Compare a run's observed names with its core and selected-feature obligations."""

    observed = set(observed_metrics)
    required = required_grpo_metrics(features)
    return GRPOEvidenceStatus(required=required, missing=frozenset(required - observed))


def _validate_metric_value(name: str, value: float) -> None:
    if name.startswith("train/rl/active_sampling_round_") and value < 0:
        raise ValueError(f"GRPO metric {name!r} cannot be negative")
    if name in _RATIO_METRICS and not 0 <= value <= 1:
        raise ValueError(f"GRPO ratio metric {name!r} must be between zero and one")
    if name in _NON_NEGATIVE_METRICS and value < 0:
        raise ValueError(f"GRPO metric {name!r} cannot be negative")


__all__ = [
    "ACTIVE_SAMPLING_ROUND_KINDS",
    "EPISODE_ENDING_COUNT_METRICS",
    "EPISODE_ENDING_RATE_METRICS",
    "GRPOEvidenceStatus",
    "GRPOObservationFeatures",
    "NormalizedGRPOStep",
    "active_sampling_round_metric",
    "assess_grpo_evidence",
    "episode_ending_counts",
    "episode_ending_metrics",
    "episode_ending_rates",
    "normalize_grpo_metrics",
    "required_grpo_metrics",
]
