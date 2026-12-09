"""Backend-neutral contracts for round-based multi-turn self-distillation (``train.self_distill``).

An episode is one fresh Verifiers trajectory of the current policy, kept as its exact token chain: the first prompt,
then alternating sampled actions (with their sampling log-probabilities) and environment context (tool results and
other inserted messages, with the chat messages they rendered). A teacher-context provider returns a
``TeacherView``: how the teacher re-reads the same tokens (a privileged first message, notes before given turns,
optionally an empty thinking block) and which turns are trained. Providers are environment or project policy; the
train package ships only two generic ones (``none`` and ``outcome``).
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, cast

from posttrain.common import JsonValue, TraceObservation

from .online_rl import EnvironmentRollout, PolicyTurnRequest, PolicyTurnResult
from .profiles import SelfDistillationSettings

type ChatMessage = Mapping[str, JsonValue]


@dataclass(frozen=True, slots=True)
class ChainSegment:
    """One action (sampled by the policy) or context (rendered environment input) segment.

    ``text`` is an action's decoded text (special tokens skipped), the reply as the policy's parser read it; the
    rollout host fills it so providers can read what the policy wrote without a tokenizer.
    """

    kind: Literal["action", "context"]
    token_ids: tuple[int, ...]
    logprobs: tuple[float, ...] = ()
    messages: tuple[ChatMessage, ...] | None = None
    text: str | None = None

    def __post_init__(self) -> None:
        if not self.token_ids:
            raise ValueError("chain segments cannot be empty")
        if self.kind == "action" and len(self.logprobs) != len(self.token_ids):
            raise ValueError("action segments need one sampling log-probability per token")
        if self.kind == "context" and self.logprobs:
            raise ValueError("context segments carry no sampling log-probabilities")
        if self.logprobs and not all(math.isfinite(value) for value in self.logprobs):
            raise ValueError("sampling log-probabilities must be finite")
        if self.kind == "context" and self.text is not None:
            raise ValueError("only action segments carry decoded text")


@dataclass(frozen=True, slots=True)
class ExactTokenChain:
    """The exact tokens of one multi-turn episode."""

    segments: tuple[ChainSegment, ...]
    first_messages: tuple[ChatMessage, ...]
    tools: tuple[Mapping[str, JsonValue], ...] = ()

    def __post_init__(self) -> None:
        if not self.segments or self.segments[0].kind != "context":
            raise ValueError("an exact token chain starts with its rendered first prompt")
        if not any(segment.kind == "action" for segment in self.segments):
            raise ValueError("an exact token chain needs at least one sampled action")
        if not any(message.get("role") == "user" for message in self.first_messages):
            raise ValueError("an exact token chain needs its first user message")

    @property
    def turns(self) -> int:
        return sum(segment.kind == "action" for segment in self.segments)

    def as_dict(self, episode_id: str) -> dict[str, JsonValue]:
        """The JSON shape the TRL fork's ``TokenChain.from_dict`` reads."""

        return {
            "id": episode_id,
            "messages0": [dict(message) for message in self.first_messages],
            "tools": [dict(tool) for tool in self.tools],
            "segments": [
                {
                    "kind": segment.kind,
                    "ids": list(segment.token_ids),
                    "logprobs": list(segment.logprobs) if segment.kind == "action" else None,
                    "messages": None if segment.messages is None else [dict(m) for m in segment.messages],
                }
                for segment in self.segments
            ],
        }


@dataclass(frozen=True, slots=True)
class SelfDistillationEpisode:
    """One admitted fresh trajectory with its verified outcome.

    ``native_trace`` is the environment's own trace of the episode, unchanged (for Verifiers, the terminal trace
    record the rollout bridge observed). Project teacher-context providers read their environment's evidence from it;
    the generic providers do not use it.
    """

    episode_id: str
    example_id: str
    prompt_group_id: str
    reward: float
    is_truncated: bool
    chain: ExactTokenChain
    final_text: str = ""
    native_trace: TraceObservation | None = None

    def succeeded(self, threshold: float) -> bool:
        return self.reward >= threshold


@dataclass(frozen=True, slots=True)
class TeacherView:
    """How the teacher re-reads one episode (see the TRL fork's ``TeacherContext``)."""

    first_message: str | None = None
    notes: Mapping[int, str] = field(default_factory=dict)
    note_role: Literal["tool", "user"] = "tool"
    user_notes: Mapping[int, str] = field(default_factory=dict)
    last_turn: int | None = None
    extra_turns: tuple[int, ...] = ()
    stop_decision_turn: int | None = None
    weight: float = 1.0

    def __post_init__(self) -> None:
        if any(turn < 1 for turn in (*self.notes, *self.user_notes, *self.extra_turns)):
            raise ValueError("teacher-view turns are 1-based")
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("teacher-view weight must be finite and non-negative")


class TeacherContextProvider(Protocol):
    """Return the teacher's view of ``episode`` (``None`` excludes it from training).

    ``group`` holds every episode of the same prompt group in this round, ``episode`` included.
    """

    def __call__(
        self,
        episode: SelfDistillationEpisode,
        group: Sequence[SelfDistillationEpisode],
        settings: SelfDistillationSettings,
    ) -> TeacherView | None: ...


OUTCOME_HEADER = "Feedback from an earlier attempt at this task:"


def no_teacher_context(
    episode: SelfDistillationEpisode,
    group: Sequence[SelfDistillationEpisode],
    settings: SelfDistillationSettings,
) -> TeacherView:
    """The teacher reads exactly what the student read (EMA consistency or start-adapter regularization)."""

    del episode, group, settings
    return TeacherView()


def outcome_teacher_context(
    episode: SelfDistillationEpisode,
    group: Sequence[SelfDistillationEpisode],
    settings: SelfDistillationSettings,
) -> TeacherView:
    """SDPO's reprompt, generalized to multi-turn: the teacher's first message carries the attempt's verified
    outcome and, when a sibling in the same prompt group succeeded, that sibling's final answer."""

    user = next(m for m in episode.chain.first_messages if m.get("role") == "user")
    content = user.get("content")
    if not isinstance(content, str):
        return TeacherView()
    passed = episode.succeeded(settings.success_threshold)
    lines = [OUTCOME_HEADER, f"That attempt {'passed' if passed else 'did not pass'} (reward {episode.reward:g})."]
    if not passed:
        sibling = next(
            (
                other
                for other in group
                if other.episode_id != episode.episode_id
                and other.succeeded(settings.success_threshold)
                and other.final_text.strip()
            ),
            None,
        )
        if sibling is not None:
            lines.append("A successful attempt ended with:\n" + sibling.final_text.strip())
    lines.append("Correctly solve the original task.")
    return TeacherView(first_message=content + "\n\n" + "\n".join(lines))


_BUILTIN_PROVIDERS: Mapping[str, TeacherContextProvider] = {
    "none": no_teacher_context,
    "outcome": outcome_teacher_context,
}


def resolve_teacher_context_provider(name: str) -> TeacherContextProvider:
    """``none``, ``outcome``, or ``package.module:callable`` (imported from the job's environment)."""

    if name in _BUILTIN_PROVIDERS:
        return _BUILTIN_PROVIDERS[name]
    module_name, separator, attribute = name.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError(f"teacher context provider {name!r} must be 'package.module:callable'")
    provider = getattr(importlib.import_module(module_name), attribute, None)
    if not callable(provider):
        raise ValueError(f"teacher context provider {name!r} is not callable")
    # An imported callable is trusted to follow the protocol; its signature is not checked here.
    return cast(TeacherContextProvider, provider)


@dataclass(slots=True)
class TurnRecorder:
    """Record each policy turn's rendered prompt and its new environment messages.

    The self-distillation generator calls ``record`` once per turn. ``chain_for`` then splits a trajectory's exact
    tokens into segments and attaches, to each between-turn context segment, the messages it rendered (looked up by
    the exact token prefix that ends with that segment).
    """

    _messages_by_prefix: dict[tuple[int, ...], tuple[ChatMessage, ...]] = field(default_factory=dict)
    _first_by_prefix: dict[tuple[int, ...], tuple[tuple[ChatMessage, ...], tuple[Mapping[str, JsonValue], ...]]] = (
        field(default_factory=dict)
    )

    def record(self, request: PolicyTurnRequest, result: PolicyTurnResult) -> None:
        prefix = tuple(result.prompt_ids)
        if request.previous_prompt_ids:
            self._messages_by_prefix[prefix] = tuple(request.messages[request.tail_start :])
        else:
            self._first_by_prefix[prefix] = (tuple(request.messages), tuple(request.tools))

    def clear(self) -> None:
        self._messages_by_prefix.clear()
        self._first_by_prefix.clear()

    def chain_for(self, rollout: EnvironmentRollout) -> ExactTokenChain | str:
        """The rollout's chain, or the reason it cannot be distilled exactly."""

        first = self._first_by_prefix.get(tuple(rollout.prompt_ids))
        if first is None:
            return "first_prompt_not_recorded"
        if not rollout.sampling_logprobs:
            return "missing_sampling_logprobs"
        first_messages, tools = first
        segments = [ChainSegment("context", tuple(rollout.prompt_ids))]
        prefix = list(rollout.prompt_ids)
        start = 0
        mask = rollout.env_mask
        while start < len(mask):
            end = start
            while end < len(mask) and mask[end] == mask[start]:
                end += 1
            ids = tuple(rollout.completion_ids[start:end])
            if mask[start]:
                segments.append(ChainSegment("action", ids, tuple(rollout.sampling_logprobs[start:end])))
            else:
                prefix_after = (*prefix, *ids)
                messages = self._messages_by_prefix.get(tuple(prefix_after))
                segments.append(ChainSegment("context", ids, messages=messages))
            prefix.extend(ids)
            start = end
        return ExactTokenChain(tuple(segments), first_messages, tools)


def group_episodes(
    episodes: Sequence[SelfDistillationEpisode],
) -> dict[str, list[SelfDistillationEpisode]]:
    groups: dict[str, list[SelfDistillationEpisode]] = {}
    for episode in episodes:
        groups.setdefault(episode.prompt_group_id, []).append(episode)
    return groups


def teacher_views(
    episodes: Sequence[SelfDistillationEpisode],
    provider: TeacherContextProvider | Callable[..., TeacherView | None],
    settings: SelfDistillationSettings,
) -> list[tuple[SelfDistillationEpisode, TeacherView | None]]:
    groups = group_episodes(episodes)
    return [(episode, provider(episode, groups[episode.prompt_group_id], settings)) for episode in episodes]


__all__ = [
    "ChainSegment",
    "ExactTokenChain",
    "OUTCOME_HEADER",
    "SelfDistillationEpisode",
    "TeacherContextProvider",
    "TeacherView",
    "TurnRecorder",
    "group_episodes",
    "no_teacher_context",
    "outcome_teacher_context",
    "resolve_teacher_context_provider",
    "teacher_views",
]
