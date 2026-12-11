"""Canonical, framework-neutral post-training dataset records."""

from __future__ import annotations

import base64
import binascii
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, Protocol, runtime_checkable

from posttrain.common import JsonValue

_ID = re.compile(r"^[a-z0-9][a-z0-9._/-]*$")

type MessageRecord = Mapping[str, JsonValue]
type ToolRecord = Mapping[str, JsonValue]
type DatasetKind = Literal["supervised", "preference", "rollout"]


def _validate_id(value: str) -> None:
    if not _ID.fullmatch(value):
        raise ValueError(f"dataset and example ids must be stable and lowercase, got {value!r}")


def _freeze_mapping(value: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    return MappingProxyType(dict(value))


def _freeze_records(records: tuple[Mapping[str, JsonValue], ...]) -> tuple[Mapping[str, JsonValue], ...]:
    return tuple(_freeze_mapping(record) for record in records)


_IMAGE_PART_TYPES = frozenset({"image_url", "image"})
_IMAGE_DATA_URL = re.compile(r"^data:image/[a-z0-9.+-]+;base64,(?P<body>[A-Za-z0-9+/=\s]+)$", re.IGNORECASE)


def message_image_parts(message: Mapping[str, JsonValue]) -> tuple[Mapping[str, JsonValue], ...]:
    """Image content parts of one message, in order."""

    content = message.get("content")
    if not isinstance(content, list | tuple):
        return ()
    return tuple(part for part in content if isinstance(part, Mapping) and part.get("type") in _IMAGE_PART_TYPES)


def _validate_image_part(part: Mapping[str, JsonValue], *, field_name: str) -> None:
    """Accept only images carried inline, so the dataset digest covers them and jobs need no network."""

    image_url = part.get("image_url")
    url = image_url.get("url") if isinstance(image_url, Mapping) else None
    match = _IMAGE_DATA_URL.match(url) if isinstance(url, str) else None
    if part.get("type") != "image_url" or match is None:
        raise ValueError(
            f"{field_name} images must be OpenAI image_url parts with a base64 data:image/... URL; "
            "remote URLs, paths and other image shapes are not supported"
        )
    try:
        base64.b64decode(match.group("body"), validate=False)
    except (binascii.Error, ValueError) as error:
        raise ValueError(f"{field_name} image data URL is not valid base64") from error


def _freeze_messages(messages: tuple[MessageRecord, ...], *, field_name: str) -> tuple[MessageRecord, ...]:
    if not messages:
        raise ValueError(f"{field_name} messages cannot be empty")
    frozen: list[MessageRecord] = []
    for message in messages:
        role = message.get("role")
        if not isinstance(role, str) or not role.strip():
            raise ValueError(f"{field_name} messages require a non-empty role")
        if message.get("content") is None and message.get("tool_calls") is None:
            raise ValueError(f"{field_name} messages require content or tool calls")
        for part in message_image_parts(message):
            _validate_image_part(part, field_name=field_name)
        frozen.append(_freeze_mapping(message))
    return tuple(frozen)


@dataclass(frozen=True, slots=True)
class DatasetDescriptor:
    """Identity available before a potentially expensive source materialization."""

    id: str
    revision: str
    kind: DatasetKind
    schema_version: int = 1
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)
    num_examples: int | None = None

    def __post_init__(self) -> None:
        _validate_id(self.id)
        if not self.revision.strip() or self.schema_version < 1:
            raise ValueError("dataset revision and positive schema version are required")
        if self.num_examples is not None and self.num_examples < 1:
            raise ValueError("declared dataset example count must be positive")
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))


@dataclass(frozen=True, slots=True)
class SupervisedExample:
    """One conversation with explicit message-level training targets."""

    id: str
    messages: tuple[MessageRecord, ...]
    trainable_message_indices: tuple[int, ...]
    tools: tuple[ToolRecord, ...] = ()
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_id(self.id)
        messages = _freeze_messages(self.messages, field_name="supervised")
        indices = self.trainable_message_indices
        if not indices or tuple(sorted(set(indices))) != indices:
            raise ValueError("supervised targets must be non-empty, unique, ordered message indices")
        if indices[-1] >= len(messages) or indices[0] < 0:
            raise ValueError("supervised target index is outside the message sequence")
        object.__setattr__(self, "messages", messages)
        object.__setattr__(self, "tools", _freeze_records(self.tools))
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))

    def message_records(self) -> list[dict[str, JsonValue]]:
        return [dict(message) for message in self.messages]

    def tool_records(self) -> list[dict[str, JsonValue]]:
        return [dict(tool) for tool in self.tools]

    @property
    def image_count(self) -> int:
        return sum(len(message_image_parts(message)) for message in self.messages)


@dataclass(frozen=True, slots=True)
class SupervisedDataset:
    """Immutable materialized SFT snapshot; also a zero-cost source."""

    id: str
    revision: str
    examples: tuple[SupervisedExample, ...]
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)
    schema_version: int = 1

    def __post_init__(self) -> None:
        ids = tuple(example.id for example in self.examples)
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("supervised datasets require non-empty, unique example ids")
        descriptor = self.descriptor
        object.__setattr__(self, "metadata", descriptor.metadata)

    @property
    def descriptor(self) -> DatasetDescriptor:
        return DatasetDescriptor(
            self.id,
            self.revision,
            "supervised",
            self.schema_version,
            self.metadata,
            len(self.examples),
        )

    def load(self) -> SupervisedDataset:
        return self

    @property
    def modalities(self) -> tuple[str, ...]:
        """Input modalities the examples use: ``("text",)`` or ``("text", "image")``."""

        return ("text", "image") if any(example.image_count for example in self.examples) else ("text",)


@dataclass(frozen=True, slots=True)
class PreferenceExample:
    """One prompt with preferred and rejected canonical continuations."""

    id: str
    prompt: tuple[MessageRecord, ...]
    chosen: tuple[MessageRecord, ...]
    rejected: tuple[MessageRecord, ...]
    chosen_score: float | None = None
    rejected_score: float | None = None
    chosen_trace_id: str | None = None
    rejected_trace_id: str | None = None
    tools: tuple[ToolRecord, ...] = ()
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_id(self.id)
        prompt = _freeze_messages(self.prompt, field_name="preference prompt")
        chosen = _freeze_messages(self.chosen, field_name="chosen continuation")
        rejected = _freeze_messages(self.rejected, field_name="rejected continuation")
        if chosen == rejected:
            raise ValueError("chosen and rejected continuations must differ")
        if (self.chosen_score is None) != (self.rejected_score is None):
            raise ValueError("preference scores must either both be present or both be absent")
        if self.chosen_score is not None and self.rejected_score is not None:
            if self.chosen_score <= self.rejected_score:
                raise ValueError("chosen score must be strictly greater than rejected score")
        object.__setattr__(self, "prompt", prompt)
        object.__setattr__(self, "chosen", chosen)
        object.__setattr__(self, "rejected", rejected)
        object.__setattr__(self, "tools", _freeze_records(self.tools))
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))

    def prompt_records(self) -> list[dict[str, JsonValue]]:
        return [dict(message) for message in self.prompt]

    def chosen_records(self) -> list[dict[str, JsonValue]]:
        return [dict(message) for message in self.chosen]

    def rejected_records(self) -> list[dict[str, JsonValue]]:
        return [dict(message) for message in self.rejected]

    def tool_records(self) -> list[dict[str, JsonValue]]:
        return [dict(tool) for tool in self.tools]


@dataclass(frozen=True, slots=True)
class PreferenceDataset:
    """Immutable materialized preference snapshot; also a zero-cost source."""

    id: str
    revision: str
    examples: tuple[PreferenceExample, ...]
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)
    schema_version: int = 1

    def __post_init__(self) -> None:
        ids = tuple(example.id for example in self.examples)
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("preference datasets require non-empty, unique example ids")
        descriptor = self.descriptor
        object.__setattr__(self, "metadata", descriptor.metadata)

    @property
    def descriptor(self) -> DatasetDescriptor:
        return DatasetDescriptor(
            self.id,
            self.revision,
            "preference",
            self.schema_version,
            self.metadata,
            len(self.examples),
        )

    def load(self) -> PreferenceDataset:
        return self


@runtime_checkable
class SupervisedDataSource(Protocol):
    @property
    def descriptor(self) -> DatasetDescriptor: ...

    def load(self) -> SupervisedDataset: ...


@runtime_checkable
class PreferenceDataSource(Protocol):
    @property
    def descriptor(self) -> DatasetDescriptor: ...

    def load(self) -> PreferenceDataset: ...


@dataclass(frozen=True, slots=True)
class RolloutExample:
    id: str
    prompt: str
    metadata: Mapping[str, JsonValue]

    def __post_init__(self) -> None:
        _validate_id(self.id)
        if not self.prompt.strip():
            raise ValueError("rollout examples require a non-empty prompt")
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))


@dataclass(frozen=True, slots=True)
class RolloutDataset:
    id: str
    revision: str
    examples: tuple[RolloutExample, ...]

    def __post_init__(self) -> None:
        DatasetDescriptor(self.id, self.revision, "rollout")
        ids = tuple(example.id for example in self.examples)
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("rollout datasets require non-empty, unique example ids")


__all__ = [
    "message_image_parts",
    "DatasetDescriptor",
    "MessageRecord",
    "PreferenceDataSource",
    "PreferenceDataset",
    "PreferenceExample",
    "RolloutDataset",
    "RolloutExample",
    "SupervisedDataSource",
    "SupervisedDataset",
    "SupervisedExample",
    "ToolRecord",
]
