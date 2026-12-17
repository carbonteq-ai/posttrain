"""TRL policy-generation adapter for environment-driven online-RL bridges."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any, Literal, cast

from posttrain.common import ModelVariant

from ...bindings import TrainingBinding
from ...integrations.verifiers_generation import (
    encode_parser_evidence,
    prepare_parser_evidence,
    raise_context_rejected,
)
from ...online_rl import PolicySampling, PolicyTurnRequest, PolicyTurnResult
from ...policy_messages import ToolCallAdmission, parsed_policy_message
from ...profiles import CAPOSettings, GDPOSettings, GRPOSettings, OnPolicyDistillationSettings, SAMPOSettings
from ...rendering import bridged_message_spans, create_renderer, full_render_messages


class TrlPolicyGenerator:
    """Expose the trainer's already-loaded policy as a backend-neutral turn generator."""

    def __init__(
        self,
        trainer: Any,
        tokenizer: Any,
        model: ModelVariant,
        settings: GRPOSettings | SAMPOSettings | GDPOSettings | CAPOSettings | OnPolicyDistillationSettings,
        training: TrainingBinding,
        *,
        retain_generation_logprobs: bool = False,
    ) -> None:
        self._trainer = trainer
        self._tokenizer = tokenizer
        self._renderer = create_renderer(tokenizer, model, training.renderer)
        prepare_parser_evidence()
        self._parser_configuration = {
            "renderer_selection": asdict(training.renderer),
            "model_variant": model.id,
            "tokenizer_fingerprint": model.tokenizer_fingerprint,
            "chat_template": getattr(tokenizer, "chat_template", None),
        }
        self._tool_call_protocol = model.conversation.tool_calls
        self._max_completion_length = settings.max_completion_length
        self._retain_generation_logprobs = retain_generation_logprobs
        self._tool_call_admission: ToolCallAdmission = (
            "verifiers-train-client" if getattr(settings, "policy_updates", None) is not None else "strict"
        )
        if retain_generation_logprobs:
            if "return_generation_logprobs" not in inspect.signature(trainer._generate_single_turn).parameters:  # noqa: SLF001
                raise ValueError("selected TRL generator cannot retain native sampled log probabilities")
        self._lock = asyncio.Lock()
        self._pending: list[
            tuple[
                Sequence[int],
                asyncio.Future[tuple[Sequence[int], Sequence[float] | None]],
            ]
        ] = []
        self._flush_task: asyncio.Task[None] | None = None

    async def generate(self, request: PolicyTurnRequest) -> PolicyTurnResult:
        generation_kwargs = getattr(getattr(self._trainer, "args", None), "generation_kwargs", None)
        presence_penalty = (
            generation_kwargs.get("presence_penalty", 0.0) if isinstance(generation_kwargs, dict) else 0.0
        )
        expected = PolicySampling(
            max_tokens=self._max_completion_length,
            temperature=float(self._trainer.temperature),
            top_p=float(self._trainer.top_p),
            top_k=int(getattr(self._trainer, "top_k", 0)),
            min_p=(None if getattr(self._trainer, "min_p", None) is None else float(self._trainer.min_p)),
            repetition_penalty=float(getattr(self._trainer, "repetition_penalty", 1.0)),
            presence_penalty=float(presence_penalty),
        )
        if request.sampling != expected:
            raise ValueError(
                f"environment sampling {request.sampling!r} does not match the loaded TRL generator {expected!r}"
            )
        messages = [cast(dict[str, Any], dict(message)) for message in request.messages]
        tools = [cast(dict[str, Any], dict(tool)) for tool in request.tools]
        rendered = None
        if request.previous_prompt_ids:
            rendered = self._renderer.bridge_to_next_turn(
                list(request.previous_prompt_ids),
                list(request.previous_completion_ids),
                messages[request.tail_start :],
                tools=tools or None,
            )
        if rendered is None:
            rendered = self._renderer.render(
                full_render_messages(messages), tools=tools or None, add_generation_prompt=True
            )
            spans = tuple(rendered.message_token_spans())
        else:
            spans = bridged_message_spans(rendered, request.tail_start, len(request.previous_token_ids))

        max_model_len = getattr(getattr(self._trainer, "args", None), "vllm_max_model_length", None)
        if max_model_len is not None and len(rendered.token_ids) >= max_model_len:
            # Concurrent episodes share one vLLM call, which fails as a whole on a prompt that does not fit.
            raise_context_rejected(len(rendered.token_ids), max_model_len)
        completion_ids, logprobs = await self._generate_tokens(rendered.token_ids)
        token_ids = tuple(int(value) for value in completion_ids)
        if not token_ids:
            raise RuntimeError("the policy generator returned an empty completion")
        sampled_logprobs = () if logprobs is None else tuple(float(value) for value in logprobs)
        # The prompt may prefill an open thought (LFM2.5-2.6B ends its generation
        # prompt with <think>); the renderer needs it to attribute reasoning.
        parsed = self._renderer.parse_response(
            list(token_ids), tools=tools or None, prompt_ids=list(rendered.token_ids)
        )
        message = parsed_policy_message(
            parsed,
            token_ids,
            self._tokenizer,
            tool_call_protocol=self._tool_call_protocol,
            tools=tools,
            # Resolved policy collection must preserve the existing Verifiers
            # train-client admission used by native veRL. Named nonconforming
            # calls reach the tool and yield native validation evidence; their
            # original syntax remains in the turn's generated-call evidence.
            admission=self._tool_call_admission,
        )
        finish_reason = _finish_reason(
            token_ids,
            frozenset(self._renderer.get_stop_token_ids()),
            (
                any(item.status.value == "ok" for item in parsed.tool_calls)
                if self._tool_call_admission == "verifiers-train-client"
                else bool(message.get("tool_calls"))
            ),
            self._max_completion_length,
        )
        raw_response = _openai_response(message, finish_reason)
        return PolicyTurnResult(
            message=message,
            prompt_ids=tuple(int(value) for value in rendered.token_ids),
            completion_ids=token_ids,
            completion_logprobs=sampled_logprobs,
            finish_reason=finish_reason,
            prompt_message_spans=spans,
            prompt_is_content=tuple(bool(value) for value in rendered.is_content),
            raw_response=raw_response,
            reasoning_tokens=getattr(parsed, "reasoning_tokens", None),
            parser_evidence=encode_parser_evidence(
                parsed,
                token_ids,
                message,
                self._renderer,
                configuration={**self._parser_configuration, "admission": self._tool_call_admission, "tools": tools},
            ),
        )

    async def _generate_tokens(
        self,
        prompt_ids: Sequence[int],
    ) -> tuple[Sequence[int], Sequence[float] | None]:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[tuple[Sequence[int], Sequence[float] | None]] = loop.create_future()
        self._pending.append((prompt_ids, future))
        if self._flush_task is None:
            self._flush_task = asyncio.create_task(self._flush_pending())
        return await future

    def _accepts_num_generations(self) -> bool:
        return "num_generations" in inspect.signature(self._trainer._generate_single_turn).parameters  # noqa: SLF001

    async def _flush_pending(self) -> None:
        # Let concurrently scheduled environment turns reach the queue before
        # issuing the synchronous trainer call.
        await asyncio.sleep(0)
        pending: list[
            tuple[
                Sequence[int],
                asyncio.Future[tuple[Sequence[int], Sequence[float] | None]],
            ]
        ] = []
        try:
            # Waiting for the trainer lock yields to the event loop. Drain until
            # no later turn remains queued so none can be stranded behind this
            # already-scheduled flush task.
            while self._pending:
                pending, self._pending = self._pending, []
                active = [(prompt_ids, future) for prompt_ids, future in pending if not future.cancelled()]
                if not active:
                    continue
                async with self._lock:
                    # TRL's colocated vLLM surface is synchronous. Running it on
                    # this event-loop thread prevents peer episodes from serving
                    # MCP/state requests or queuing their next model turn for the
                    # entire generation. Keep GPU calls serialized, but move the
                    # blocking boundary to one worker thread so environment work
                    # and late-turn admission remain live.
                    # TRL 1.20: (prompt_ids, images, multimodal_fields,
                    # num_generations) -> (completion_ids, logprobs,
                    # sampling_mask). Each queued prompt is one episode turn,
                    # so it asks for exactly one completion. The distillation
                    # trainer always samples one and takes no num_generations.
                    generated = await asyncio.to_thread(
                        self._trainer._generate_single_turn,  # noqa: SLF001 - pinned adapter
                        [list(prompt_ids) for prompt_ids, _future in active],
                        None,
                        {},
                        **({"num_generations": 1} if self._accepts_num_generations() else {}),
                        **({"return_generation_logprobs": True} if self._retain_generation_logprobs else {}),
                    )
                    completion_ids, logprobs = generated[0], generated[1]
                if len(completion_ids) != len(active):
                    raise RuntimeError(
                        f"the policy generator returned {len(completion_ids)} completions for {len(active)} prompts"
                    )
                if logprobs is not None and len(logprobs) != len(active):
                    raise RuntimeError(
                        f"the policy generator returned {len(logprobs)} logprob rows for {len(active)} prompts"
                    )
                for index, (_prompt_ids, future) in enumerate(active):
                    if not future.cancelled():
                        future.set_result(
                            (
                                completion_ids[index],
                                None if logprobs is None else logprobs[index],
                            )
                        )
        except BaseException as exc:
            for _prompt_ids, future in [*pending, *self._pending]:
                if not future.done():
                    future.set_exception(exc)
            self._pending = []
        finally:
            self._flush_task = None
            if self._pending:
                self._flush_task = asyncio.create_task(self._flush_pending())


def _finish_reason(
    completion_ids: tuple[int, ...],
    stop_token_ids: frozenset[int],
    has_tool_calls: bool,
    max_completion_length: int,
) -> Literal["stop", "length", "tool_calls"]:
    if has_tool_calls:
        return "tool_calls"
    if completion_ids[-1] in stop_token_ids:
        return "stop"
    if len(completion_ids) >= max_completion_length:
        return "length"
    return "stop"


def _openai_response(message: dict[str, Any], finish_reason: str) -> dict[str, Any]:
    wire_message = dict(message)
    tool_calls = wire_message.get("tool_calls")
    if isinstance(tool_calls, list):
        wire_message["tool_calls"] = [
            {
                "id": str(call["id"]),
                "type": "function",
                "function": {
                    "name": str(call["name"]),
                    "arguments": str(call["arguments"]),
                },
            }
            for call in tool_calls
        ]
    return {
        "id": "posttrain-policy-turn",
        "object": "chat.completion",
        "created": 0,
        "choices": [{"index": 0, "message": wire_message, "finish_reason": finish_reason}],
    }


__all__ = ["TrlPolicyGenerator"]
