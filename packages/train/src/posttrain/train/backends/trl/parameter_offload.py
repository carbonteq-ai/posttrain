"""Move the trainer's tensors to CPU while a colocated vLLM engine generates.

A colocated TRL job keeps two copies of the base weights on one GPU: the trainer's and vLLM's. Between optimizer
updates the trainer copy is idle, so ``runtime.parameter_offload`` moves it (parameters, buffers and any gradients)
to CPU while vLLM holds its KV cache, and ``runtime.optimizer_offload`` does the same for optimizer state.

``TrainerOffload.bind_engine`` wraps the engine instance's ``wake_up`` and ``sleep``. A wake that restores the KV cache
(``tags`` containing ``"kv_cache"``, or no tags) first moves the trainer out; ``sleep`` first releases vLLM memory and
then moves the trainer back. A weights-only wake leaves the trainer in place, because full-weight synchronization
reads its parameters. The trainer copy and the KV cache are therefore never on the GPU at the same time.

Tensors move by swapping ``tensor.data`` with reusable (pinned when CUDA is available) host buffers, so ``Parameter``
objects keep their identity: optimizer references, tied weights and PEFT adapters remain valid and the restored
values are bit-identical.
"""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from posttrain.common import JsonValue, RunContext

_GIB = 1024**3


@dataclass(slots=True)
class OffloadStatistics:
    """Measured transitions of one job; memory values are this process's CUDA allocator in GiB."""

    offloads: int = 0
    restores: int = 0
    offload_seconds: list[float] = field(default_factory=list)
    restore_seconds: list[float] = field(default_factory=list)
    offloaded_gib: float = 0.0
    allocated_before_offload_gib: list[float] = field(default_factory=list)
    allocated_after_offload_gib: list[float] = field(default_factory=list)
    reserved_after_offload_gib: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, JsonValue]:
        def peak(values: Sequence[float]) -> float | None:
            return round(max(values), 4) if values else None

        def mean(values: Sequence[float]) -> float | None:
            return round(sum(values) / len(values), 4) if values else None

        return {
            "offloads": self.offloads,
            "restores": self.restores,
            "offloaded_gib": round(self.offloaded_gib, 4),
            "offload_seconds_mean": mean(self.offload_seconds),
            "offload_seconds_max": peak(self.offload_seconds),
            "restore_seconds_mean": mean(self.restore_seconds),
            "restore_seconds_max": peak(self.restore_seconds),
            "trainer_allocated_before_offload_gib_max": peak(self.allocated_before_offload_gib),
            "trainer_allocated_while_offloaded_gib_max": peak(self.allocated_after_offload_gib),
            "trainer_reserved_while_offloaded_gib_max": peak(self.reserved_after_offload_gib),
        }


def restores_kv_cache(tags: Iterable[str] | None) -> bool:
    """Whether a vLLM ``wake_up(tags)`` call allocates the KV cache (no tags wakes everything)."""

    return tags is None or "kv_cache" in tags


class TrainerOffload:
    """Offload and restore a trainer's tensors around colocated generation."""

    def __init__(
        self,
        torch: Any,
        *,
        parameters: bool,
        optimizer_state: bool,
        context: RunContext | None = None,
        pin_memory: bool | None = None,
    ) -> None:
        if not parameters and not optimizer_state:
            raise ValueError("trainer offload needs parameter or optimizer-state offload selected")
        self._torch = torch
        self.parameters = parameters
        self.optimizer_state = optimizer_state
        self._context = context
        cuda = getattr(torch, "cuda", None)
        self._cuda = cuda is not None and bool(cuda.is_available())
        self._pin = self._cuda if pin_memory is None else pin_memory
        self._modules: Callable[[], Iterable[Any]] = tuple
        self._optimizer: Callable[[], Any] = _none
        self._host: dict[int, Any] = {}
        self._placed: list[tuple[Any, Any]] = []
        self.offloaded = False
        self.statistics = OffloadStatistics()

    def track(self, modules: Callable[[], Iterable[Any]], optimizer: Callable[[], Any] | None = None) -> None:
        """Select what moves: the trainer's modules and its (possibly wrapped) optimizer, resolved at each offload."""

        self._modules = modules
        self._optimizer = optimizer or _none

    def offload(self) -> None:
        """Copy every tracked accelerator tensor into its host buffer, then point the tensor at it."""

        if self.offloaded:
            return
        started = time.perf_counter()
        before = self._allocated_gib()
        tensors = list(self._accelerator_tensors())
        _require_distinct_storage(tensors)
        staged = []
        host_buffers: dict[int, Any] = {}
        for tensor in tensors:
            host = self._host_buffer(tensor)
            host.copy_(tensor.data, non_blocking=self._pin)
            host_buffers[id(tensor)] = host
            staged.append((tensor, host, tensor.device))
        # Swap only after every copy finished, so a failed copy leaves the trainer untouched.
        self._synchronize()
        moved = 0
        for tensor, host, _device in staged:
            tensor.data = host
            moved += int(host.nbytes)
        # Buffers of tensors that no longer exist (for example replaced optimizer state) are released.
        self._host = host_buffers
        self._placed = [(tensor, device) for tensor, _host, device in staged]
        self.offloaded = True
        self._empty_cache()
        statistics = self.statistics
        statistics.offloads += 1
        statistics.offloaded_gib = moved / _GIB
        statistics.offload_seconds.append(time.perf_counter() - started)
        statistics.allocated_before_offload_gib.append(before)
        statistics.allocated_after_offload_gib.append(self._allocated_gib())
        statistics.reserved_after_offload_gib.append(self._reserved_gib())
        if statistics.offloads == 1 and self._context is not None:
            self._context.event(
                "trainer_parameter_offload_started",
                {
                    "parameter_offload": self.parameters,
                    "optimizer_offload": self.optimizer_state,
                    "tensors": len(staged),
                    "offloaded_gib": round(statistics.offloaded_gib, 4),
                    "trainer_allocated_before_gib": round(before, 4),
                    "trainer_allocated_after_gib": round(statistics.allocated_after_offload_gib[-1], 4),
                    "pinned_host_buffers": self._pin,
                },
            )

    def restore(self) -> None:
        """Move every offloaded tensor back to the device it came from."""

        if not self.offloaded:
            return
        started = time.perf_counter()
        for tensor, device in self._placed:
            tensor.data = tensor.data.to(device, non_blocking=self._pin)
        self._synchronize()
        self._placed = []
        self.offloaded = False
        self.statistics.restores += 1
        self.statistics.restore_seconds.append(time.perf_counter() - started)

    def bind_engine(self, engine: Any) -> None:
        """Order this offload around a colocated engine's ``wake_up`` and ``sleep`` (sync ``LLM`` or ``AsyncLLM``)."""

        wake_method = getattr(engine, "wake_up", None)
        sleep_method = getattr(engine, "sleep", None)
        if not callable(wake_method) or not callable(sleep_method):
            raise TypeError("trainer offload requires a vLLM engine with sleep mode (wake_up and sleep)")
        wake = cast(Callable[..., Any], wake_method)
        sleep = cast(Callable[..., Any], sleep_method)
        if getattr(engine, "_posttrain_trainer_offload", None) is not None:
            raise RuntimeError("this vLLM engine already has a trainer offload bound")
        offload = self

        if inspect.iscoroutinefunction(wake):

            async def wake_async(tags: list[str] | None = None, *args: Any, **kwargs: Any) -> Any:
                if restores_kv_cache(tags):
                    offload.offload()
                return await wake(tags, *args, **kwargs)

            async def sleep_async(*args: Any, **kwargs: Any) -> Any:
                result = await sleep(*args, **kwargs)
                offload.restore()
                return result

            engine.wake_up, engine.sleep = wake_async, sleep_async
        else:

            def wake_sync(tags: list[str] | None = None, *args: Any, **kwargs: Any) -> Any:
                if restores_kv_cache(tags):
                    offload.offload()
                return wake(tags, *args, **kwargs)

            def sleep_sync(*args: Any, **kwargs: Any) -> Any:
                result = sleep(*args, **kwargs)
                offload.restore()
                return result

            engine.wake_up, engine.sleep = wake_sync, sleep_sync
        engine._posttrain_trainer_offload = self  # noqa: SLF001 - marks the instance against double binding

    def emit_summary(self) -> dict[str, JsonValue]:
        summary: dict[str, JsonValue] = {
            "parameter_offload": self.parameters,
            "optimizer_offload": self.optimizer_state,
            **self.statistics.summary(),
        }
        if self._context is not None:
            self._context.event("trainer_parameter_offload_summary", summary)
        return summary

    def _accelerator_tensors(self) -> Iterator[Any]:
        seen: set[int] = set()

        def accept(tensor: Any) -> bool:
            if tensor is None or id(tensor) in seen or tensor.device.type == "cpu":
                return False
            seen.add(id(tensor))
            return True

        if self.parameters:
            for module in self._modules():
                for parameter in module.parameters():
                    if accept(parameter):
                        yield parameter
                    if accept(parameter.grad):
                        yield parameter.grad
                for buffer in module.buffers():
                    if accept(buffer):
                        yield buffer
        if self.optimizer_state:
            optimizer = self._optimizer()
            # Accelerate's AcceleratedOptimizer wraps the torch optimizer that owns the state.
            optimizer = getattr(optimizer, "optimizer", optimizer)
            for state in getattr(optimizer, "state", {}).values():
                for value in state.values():
                    if isinstance(value, self._torch.Tensor) and accept(value):
                        yield value

    def _host_buffer(self, tensor: Any) -> Any:
        host = self._host.get(id(tensor))
        if host is not None and host.shape == tensor.shape and host.dtype == tensor.dtype:
            return host
        return self._torch.empty_like(tensor, device="cpu", pin_memory=self._pin)

    def _synchronize(self) -> None:
        if self._cuda:
            self._torch.cuda.synchronize()

    def _empty_cache(self) -> None:
        if self._cuda:
            self._torch.cuda.empty_cache()

    def _allocated_gib(self) -> float:
        return self._torch.cuda.memory_allocated() / _GIB if self._cuda else 0.0

    def _reserved_gib(self) -> float:
        return self._torch.cuda.memory_reserved() / _GIB if self._cuda else 0.0


def parameter_offload_trainer_type(parent: type[Any], offload: TrainerOffload) -> type[Any]:
    """Build the colocated engine with the trainer off the GPU, then offload around every rollout.

    vLLM requires ``gpu_memory_utilization`` x device memory to be free when the engine starts, so the model moves to
    CPU before the TRL constructor builds and sleeps its colocated engine. Transformers leaves a model loaded with a
    ``device_map`` where it is during ``Trainer.__init__``; the model returns to the GPU once the engine sleeps.
    """

    class ParameterOffloadTrainer(parent):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            model = kwargs.get("model")
            if model is None:
                raise TypeError("trainer offload requires the model as a keyword argument")
            offload.track(lambda: (model,))
            offload.offload()
            super().__init__(*args, **kwargs)
            offload.track(lambda: _trainer_modules(self), lambda: getattr(self, "optimizer", None))
            engine = getattr(getattr(self, "vllm_generation", None), "llm", None)
            if engine is None:
                raise RuntimeError("trainer offload requires a colocated vLLM engine in batch request mode")
            offload.bind_engine(engine)
            # TRL put the colocated engine to sleep after constructing it.
            offload.restore()

    return ParameterOffloadTrainer


def _trainer_modules(trainer: Any) -> tuple[Any, ...]:
    modules = [trainer.model]
    reference = getattr(trainer, "ref_model", None)
    if reference is not None and reference is not trainer.model and hasattr(reference, "parameters"):
        modules.append(reference)
    return tuple(modules)


def _require_distinct_storage(tensors: Sequence[Any]) -> None:
    """Refuse tensors that view one storage: moving them separately would silently untie them."""

    owners: dict[int, int] = {}
    for index, tensor in enumerate(tensors):
        untyped = tensor.untyped_storage()
        if untyped.nbytes() == 0:
            continue
        storage = untyped.data_ptr()
        if storage in owners:
            raise RuntimeError(
                "trainer offload found two tensors sharing one device storage; moving them separately would "
                "untie them (tied weights must share one Parameter)"
            )
        owners[storage] = index


def _none() -> None:
    return None


__all__ = [
    "OffloadStatistics",
    "TrainerOffload",
    "parameter_offload_trainer_type",
    "restores_kv_cache",
]
