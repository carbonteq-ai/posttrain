"""Renderer-owned tokenization and loss attribution for training inputs."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from posttrain.common import ModelVariant
from posttrain.data import (
    PreferenceDataset,
    SupervisedDataset,
    dataset_asset_root,
    message_image_parts,
    resolve_asset_url,
)

from .profiles import TrainingRenderer


@dataclass(frozen=True, slots=True)
class RenderedSFTExample:
    id: str
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    source_length: int
    source_supervised_tokens: int
    # Image examples only: per-token modality (0 text, 1 image) and the image parts in render order. Pixel tensors
    # are not kept here; the multimodal collator rebuilds them per batch from these parts.
    mm_token_type_ids: tuple[int, ...] | None = None
    image_parts: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class RenderedPreferenceExample:
    id: str
    prompt_ids: tuple[int, ...]
    chosen_ids: tuple[int, ...]
    rejected_ids: tuple[int, ...]


# Renderer config per model family in the pinned ``carbonteq-renderers`` fork;
# every other family renders through the tokenizer's chat template.
_FAMILY_RENDERER_CONFIGS = ("lfm2.5", "k2-horizon", "nanbeige4.2", "spark2.5", "gemma4")


def renderer_config_spec(model: ModelVariant, renderer: TrainingRenderer) -> tuple[str, dict[str, Any]]:
    """Name the renderer config and its keyword arguments for a model contract.

    The result is plain data, so a backend that renders in another process
    (veRL's agent loop) rebuilds exactly the config TRL builds in-process
    through ``renderer_config_from_spec``.
    """

    if model.family != renderer.model_family:
        raise ValueError("training renderer is incompatible with the model family")
    mode = model.conversation.reasoning_mode(renderer.reasoning_mode)
    if renderer.implementation == "qwen3.5":
        enable_thinking = mode.kwargs().get("enable_thinking")
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            raise TypeError("Qwen enable_thinking must be a boolean")
        return "qwen3.5", {"enable_thinking": enable_thinking}
    template_kwargs = cast(dict[str, Any], mode.kwargs())
    name = model.family if model.family in _FAMILY_RENDERER_CONFIGS else "default"
    return name, template_kwargs


def renderer_config_from_spec(name: str, kwargs: Mapping[str, Any]) -> Any:
    """Build the pinned renderer config named by ``renderer_config_spec``."""

    try:
        from renderers import (  # pyright: ignore[reportMissingImports]
            DefaultRendererConfig,
            Gemma4RendererConfig,
            K2HorizonRendererConfig,
            LFM25RendererConfig,
            Nanbeige42RendererConfig,
            Qwen35RendererConfig,
            Spark25RendererConfig,
        )
    except ImportError as error:
        raise RuntimeError("install posttrain-train with the trl extra") from error

    configs: dict[str, Any] = {
        "qwen3.5": Qwen35RendererConfig,
        "lfm2.5": LFM25RendererConfig,
        "k2-horizon": K2HorizonRendererConfig,
        "nanbeige4.2": Nanbeige42RendererConfig,
        "spark2.5": Spark25RendererConfig,
        "gemma4": Gemma4RendererConfig,
        "default": DefaultRendererConfig,
    }
    if name not in configs:
        raise ValueError(f"unknown renderer config {name!r}")
    return configs[name](**dict(kwargs))


def create_renderer_config(
    model: ModelVariant,
    renderer: TrainingRenderer,
    *,
    structured_output: bool = False,
) -> Any:
    """Create the serializable renderer config for a model contract.

    Every catalog family has a dedicated renderer in the pinned
    ``carbonteq-renderers`` fork. It owns the family's reasoning markers,
    tool-call format, turn-end tokens and tool-result bridge, and it reports
    ``reasoning_tokens`` on every parse. ``structured_output`` is accepted for
    compatibility; dedicated renderers always parse their own tool calls.
    """
    del structured_output
    return renderer_config_from_spec(*renderer_config_spec(model, renderer))


def full_render_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Messages for a full re-render of a sampled conversation.

    Parsed assistant text keeps the newlines a policy writes after its
    reasoning block (LFM2.5 leaves ``"\n"`` before a tool call and ``"\n\n"``
    before an answer). Rendered as text they merge with the template's own
    newline after the assistant header into one token, so the renderer cannot
    find the turn's generation-prompt boundary. A token bridge never re-renders
    sampled turns; a full re-render (needed after a nonconforming tool call)
    drops that leading whitespace.
    """

    return [
        {**message, "content": message["content"].lstrip()}
        if message.get("role") == "assistant" and isinstance(message.get("content"), str)
        else dict(message)
        for message in messages
    ]


def bridged_message_spans(rendered: Any, tail_start: int, prefix_tokens: int) -> tuple[tuple[int, int] | None, ...]:
    """Spans over the full message list for a ``bridge_to_next_turn`` result.

    A bridge result attributes tokens to the new messages only; offset them
    past the retained prefix and leave the earlier messages without a span.
    """

    from renderers import RenderedTokens  # pyright: ignore[reportMissingImports]

    tail = RenderedTokens(
        message_indices=rendered.message_indices[prefix_tokens:],
        message_roles=rendered.message_roles,
    )
    return tuple(
        [None] * tail_start
        + [
            None if span is None else (span[0] + prefix_tokens, span[1] + prefix_tokens)
            for span in tail.message_token_spans()
        ]
    )


def create_renderer(
    tokenizer: Any, model: ModelVariant, renderer: TrainingRenderer, *, processor: Any | None = None
) -> Any:
    """Create the pinned renderer while honoring the shared conversation contract.

    ``processor`` is the model's image processor loaded at the pinned revision. Without it a multimodal renderer
    would load one by repository name, at whatever revision is newest, the first time it meets an image.
    """

    try:
        from renderers import (  # pyright: ignore[reportMissingImports]
            create_renderer as create,
        )
    except ImportError as error:
        raise RuntimeError("install posttrain-train with the trl extra") from error

    template = model.conversation.chat_template.text()
    if template is not None:
        tokenizer.chat_template = template
    config = create_renderer_config(model, renderer)
    active = create(tokenizer, config)
    if processor is None:
        return active
    renderer_type: Any = type(active)  # the concrete renderer class; the protocol type has no constructor
    if "processor" not in inspect.signature(renderer_type.__init__).parameters:
        raise ValueError(f"the {renderer_type.__name__} renderer for {model.family} cannot render images")
    return renderer_type(tokenizer, config, processor=processor)


def render_supervised(
    tokenizer: Any,
    model: ModelVariant,
    dataset: SupervisedDataset,
    renderer: TrainingRenderer,
    *,
    max_length: int,
    processor: Any | None = None,
    drop_over_max_length: bool = False,
    dropped: list[str] | None = None,
) -> tuple[RenderedSFTExample, ...]:
    """Render supervised examples to token ids and labels.

    An example longer than ``max_length`` is truncated when it is text, and refused when it carries images, since
    cutting through image placeholders would misalign the image features. With ``drop_over_max_length`` every such
    example is left out instead, and its id is appended to ``dropped``.
    """
    try:
        from renderers import build_training_sample  # pyright: ignore[reportMissingImports]
    except ImportError as error:
        raise RuntimeError("install posttrain-train with the trl extra") from error

    if processor is None and "image" in dataset.modalities:
        raise ValueError(
            f"supervised dataset {dataset.id!r} contains images; rendering it requires the model processor"
        )
    active_renderer = create_renderer(tokenizer, model, renderer, processor=processor)
    asset_root = dataset_asset_root(dataset.metadata)
    rendered: list[RenderedSFTExample] = []
    for example in dataset.examples:
        messages = [_resolve_images(message, asset_root) for message in example.message_records()]
        tools = example.tool_records()
        trainable = {id(messages[index]) for index in example.trainable_message_indices}
        sample = build_training_sample(
            active_renderer,
            cast(list[Any], messages),
            role_to_mask=lambda message, indices=trainable: id(message) in indices,
            tools=cast(list[Any], tools) or None,
            ensure_final_stop=True,
        )
        source_ids = tuple(sample.token_ids)
        source_loss_mask = tuple(sample.loss_mask)
        if drop_over_max_length and len(source_ids) > max_length:
            if dropped is not None:
                dropped.append(example.id)
            continue
        image_parts = tuple(part for message in messages for part in message_image_parts(message))
        modality = tuple(sample.mm_token_type_ids or ()) if image_parts else ()
        if image_parts:
            media = sample.multi_modal_data
            rendered_images = len(media.mm_items.get("image", ())) if media is not None else 0
            if rendered_images != len(image_parts) or len(modality) != len(source_ids):
                raise ValueError(
                    f"supervised example {example.id!r} has {len(image_parts)} images but the renderer produced "
                    f"{rendered_images}"
                )
            if len(source_ids) > max_length:
                # Cutting inside an image's placeholder tokens would leave image features without positions.
                raise ValueError(
                    f"supervised example {example.id!r} renders to {len(source_ids)} tokens with images, over "
                    f"max_length {max_length}; image examples are never truncated"
                )
            # Image placeholder tokens are model inputs, never targets, even inside a trainable message.
            source_loss_mask = tuple(
                include and kind == 0 for include, kind in zip(source_loss_mask, modality, strict=True)
            )
        input_ids = source_ids[:max_length]
        loss_mask = source_loss_mask[:max_length]
        if len(input_ids) != len(loss_mask) or not any(loss_mask):
            raise ValueError(f"supervised example {example.id!r} has no trainable tokens after rendering")
        labels = tuple(token if include else -100 for token, include in zip(input_ids, loss_mask, strict=True))
        rendered.append(
            RenderedSFTExample(
                example.id,
                input_ids,
                labels,
                len(source_ids),
                sum(source_loss_mask),
                modality or None,
                image_parts,
            )
        )
    return tuple(rendered)


def _resolve_images(message: dict[str, Any], asset_root: Any) -> dict[str, Any]:
    """Point a message's packaged-asset images at their files, so the renderer and collator can open them."""

    content = message.get("content")
    if not message_image_parts(message) or not isinstance(content, list):
        return message
    resolved = []
    for part in content:
        url = part.get("image_url", {}).get("url") if isinstance(part, Mapping) else None
        if isinstance(url, str):
            part = {**part, "image_url": {**part["image_url"], "url": resolve_asset_url(url, asset_root)}}
        resolved.append(part)
    return {**message, "content": resolved}


def render_preferences(
    tokenizer: Any,
    model: ModelVariant,
    dataset: PreferenceDataset,
    renderer: TrainingRenderer,
    *,
    max_length: int,
) -> tuple[RenderedPreferenceExample, ...]:
    active_renderer = create_renderer(tokenizer, model, renderer)
    rendered: list[RenderedPreferenceExample] = []
    for example in dataset.examples:
        if any(message_image_parts(message) for message in (*example.prompt, *example.chosen, *example.rejected)):
            raise ValueError(f"preference example {example.id!r} contains images; DPO trains on text only")
        prompt_messages = example.prompt_records()
        chosen_messages = example.chosen_records()
        rejected_messages = example.rejected_records()
        tools = cast(list[Any], example.tool_records()) or None
        prompt_ids = tuple(active_renderer.render_ids(prompt_messages, tools=tools, add_generation_prompt=True))
        chosen_full = tuple(active_renderer.render_ids([*prompt_messages, *chosen_messages], tools=tools))
        rejected_full = tuple(active_renderer.render_ids([*prompt_messages, *rejected_messages], tools=tools))
        if chosen_full[: len(prompt_ids)] != prompt_ids or rejected_full[: len(prompt_ids)] != prompt_ids:
            raise ValueError(f"preference example {example.id!r} violates renderer prompt-prefix equality")
        chosen_ids = chosen_full[len(prompt_ids) :]
        rejected_ids = rejected_full[len(prompt_ids) :]
        if not chosen_ids or not rejected_ids:
            raise ValueError(f"preference example {example.id!r} rendered an empty completion")
        if len(prompt_ids) + max(len(chosen_ids), len(rejected_ids)) > max_length:
            raise ValueError(
                f"preference example {example.id!r} exceeds max_length; curate or raise the settings limit"
            )
        rendered.append(RenderedPreferenceExample(example.id, prompt_ids, chosen_ids, rejected_ids))
    return tuple(rendered)


__all__ = [
    "RenderedPreferenceExample",
    "RenderedSFTExample",
    "create_renderer",
    "create_renderer_config",
    "render_preferences",
    "render_supervised",
]
