"""Shared CLI constants."""

from __future__ import annotations

from typing import Literal, get_args

DISTRIBUTION = "posttrain"

DATASET_FORMAT_CHOICES = (
    "auto",
    "messages",
    "prompt-completion",
    "alpaca",
    "sharegpt",
    "trl",
    "tulu",
    "nemo-ranked",
)

NEMO_FORMAT_CHOICES = ("auto", "messages", "nemo-ranked")

DATASET_KIND_CHOICES = ("supervised", "preference")

# Fixed option choices are Literal types: Typer renders and validates them as
# choices on every supported release (0.29 removed ``Option(click_type=...)``).
TemplateChoice = Literal["sft", "grpo"]
TEMPLATE_CHOICES: tuple[str, ...] = get_args(TemplateChoice)

RunMode = Literal["auto", "job", "generic"]
RUN_MODE_CHOICES: tuple[str, ...] = get_args(RunMode)

ExecutionProviderChoice = Literal["local", "dstack"]

QueryFormat = Literal["table", "csv", "json"]
