"""Move the trainer's tensors to CPU while a colocated vLLM engine generates.

A colocated TRL job keeps two copies of the base weights on one GPU: the trainer's and vLLM's. Between optimizer
updates the trainer copy is idle, so ``runtime.parameter_offload`` moves it (parameters, buffers and any gradients)
to CPU while vLLM holds its KV cache, and ``runtime.optimizer_offload`` does the same for optimizer state.

``TrainerOffload.bind_engine`` wraps the engine instance's ``wake_up`` and ``sleep``. A wake that restores the KV cache
(``tags`` containing ``"kv_cache"``, or no tags) first moves the trainer out; ``sleep`` first releases vLLM memory and
then moves the trainer back. A weights-only wake leaves the trainer in place, because full-weight synchronization
reads its parameters. The trainer copy and the KV cache are therefore never on the GPU at the same time.

Tensors move by swapping ``tensor.data``, so ``Parameter`` objects keep their identity: optimizer references, tied
weights and PEFT adapters remain valid and the restored values are bit-identical. With CUDA, the tensors of one
(device, dtype) share one flat pinned host buffer and, after the first restore, one flat device allocation, so each
transfer is one DMA per dtype on a dedicated copy stream. A weights-only wake starts the device-to-host copies so they
overlap it; the KV-cache wake only waits for them. A restore is enqueued with the compute stream waiting on it.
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
    offload_blocking_seconds: list[float] = field(default_factory=list)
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
            "offload_blocking_seconds_mean": mean(self.offload_blocking_seconds),
            "offload_blocking_seconds_max": peak(self.offload_blocking_seconds),
            "restore_seconds_mean": mean(self.restore_seconds),
            "restore_seconds_max": peak(self.restore_seconds),
            "trainer_allocated_before_offload_gib_max": peak(self.allocated_before_offload_gib),
            "trainer_allocated_while_offloaded_gib_max": peak(self.allocated_after_offload_gib),
            "trainer_reserved_while_offloaded_gib_max": peak(self.reserved_after_offload_gib),
        }


def restores_kv_cache(tags: Iterable[str] | None) -> bool:
    """Whether a vLLM ``wake_up(tags)`` call allocates the KV cache (no tags wakes everything)."""

    return tags is None or "kv_cache" in tags


_ALIGN_BYTES = 256
"""Slices of a flat buffer start on this boundary, so every view keeps the alignment vectorized kernels expect."""


@dataclass(slots=True)
class _Slot:
    tensor: Any
    device: Any
    shape: tuple[int, ...]
    offset: int
    numel: int
    version: int | None


@dataclass(slots=True)
class _Bucket:
    """The tensors of one (device, dtype), laid out back to back in one flat host buffer."""

    device: Any
    dtype: Any
    slots: list[_Slot]
    total: int


class TrainerOffload:
    """Offload and restore a trainer's tensors around colocated generation.

    With CUDA, tensors of one (device, dtype) share one flat pinned host buffer, and after the first restore they are
    views into one flat device allocation, so each later offload and restore is one DMA per dtype. Copies run on a
    dedicated stream: ``begin`` starts the device-to-host copies (at vLLM's weights wake, which they overlap),
    ``offload`` waits for them and swaps, and ``restore`` makes the compute stream wait for the host-to-device copy
    instead of blocking the host. Without CUDA streams (CPU, tests) each tensor is copied on its own.
    """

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
        self._bucketed = self._cuda and hasattr(cuda, "Stream")
        self._stream: Any = None
        self._modules: Callable[[], Iterable[Any]] = tuple
        self._optimizer: Callable[[], Any] = _none
        self._host: dict[Any, Any] = {}
        self._device_flat: dict[Any, tuple[Any, tuple[tuple[int, int, int], ...]]] = {}
        self._buckets: list[_Bucket] = []
        self._begun = False
        self._begin_started: float | None = None
        self._placed: list[tuple[Any, Any]] = []
        self.offloaded = False
        self.statistics = OffloadStatistics()

    def track(self, modules: Callable[[], Iterable[Any]], optimizer: Callable[[], Any] | None = None) -> None:
        """Select what moves: the trainer's modules and its (possibly wrapped) optimizer, resolved at each offload."""

        self._modules = modules
        self._optimizer = optimizer or _none

    def begin(self) -> None:
        """Start copying the trainer to host memory without releasing it (the trainer stays usable meanwhile).

        ``offload`` completes the transfer. A tensor modified in between (its ``_version`` changed) is copied again.
        """

        if self.offloaded or self._begun or not self._bucketed:
            return
        self._begin_started = time.perf_counter()
        tensors = list(self._accelerator_tensors())
        _require_disjoint_memory(tensors)
        self._buckets = self._layout(tensors)
        stream = self._copy_stream()
        torch = self._torch
        for bucket in self._buckets:
            host = self._flat_host(bucket)
            stream.wait_stream(torch.cuda.current_stream(bucket.device))
            with torch.cuda.stream(stream):
                flat = self._contiguous_source(bucket)
                if flat is not None:
                    host[: bucket.total].copy_(flat[: bucket.total], non_blocking=True)
                else:
                    for slot in bucket.slots:
                        host[slot.offset : slot.offset + slot.numel].copy_(
                            slot.tensor.data.reshape(-1), non_blocking=True
                        )
        self._begun = True

    def offload(self) -> None:
        """Finish moving every tracked accelerator tensor to host memory, then point the tensors at it."""

        if self.offloaded:
            return
        if not self._bucketed:
            self._offload_each()
            return
        started = self._begin_started if self._begun and self._begin_started is not None else time.perf_counter()
        if not self._begun:
            self.begin()
        blocking_started = time.perf_counter()
        before = self._allocated_gib()
        stream = self._copy_stream()
        torch = self._torch
        # Anything changed since begin (for example an optimizer step) is copied again, after the earlier copy.
        for bucket in self._buckets:
            host = self._host[(bucket.device, bucket.dtype)]
            with torch.cuda.stream(stream):
                stream.wait_stream(torch.cuda.current_stream(bucket.device))
                for slot in bucket.slots:
                    if slot.version is not None and getattr(slot.tensor, "_version", None) != slot.version:
                        host[slot.offset : slot.offset + slot.numel].copy_(
                            slot.tensor.data.reshape(-1), non_blocking=True
                        )
        # Swap only after every copy finished, so a failed copy leaves the trainer untouched.
        stream.synchronize()
        moved = 0
        placed = []
        for bucket in self._buckets:
            host = self._host[(bucket.device, bucket.dtype)]
            for slot in bucket.slots:
                slot.tensor.data = host[slot.offset : slot.offset + slot.numel].view(slot.shape)
                placed.append((slot.tensor, slot.device))
                moved += slot.numel * host.element_size()
        self._device_flat = {}
        self._placed = placed
        self._begun = False
        self.offloaded = True
        self._empty_cache()
        self._record_offload(started, blocking_started, before, moved, len(placed))

    def restore(self) -> None:
        """Move every offloaded tensor back to the device it came from.

        With CUDA the copy is enqueued on the copy stream and the compute stream waits for it, so the host returns at
        once and the first kernel that reads a restored tensor runs after the copy.
        """

        if not self.offloaded:
            return
        if not self._bucketed:
            self._restore_each()
            return
        started = time.perf_counter()
        torch = self._torch
        stream = self._copy_stream()
        for bucket in self._buckets:
            host = self._host[(bucket.device, bucket.dtype)]
            current = torch.cuda.current_stream(bucket.device)
            # Allocated on the compute stream, which is where the restored tensors are used and later freed.
            flat = torch.empty(bucket.total, dtype=bucket.dtype, device=bucket.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                flat.copy_(host[: bucket.total], non_blocking=True)
            current.wait_stream(stream)
            for slot in bucket.slots:
                slot.tensor.data = flat[slot.offset : slot.offset + slot.numel].view(slot.shape)
            self._device_flat[(bucket.device, bucket.dtype)] = (flat, self._signature(bucket))
        self._placed = []
        self.offloaded = False
        self.statistics.restores += 1
        self.statistics.restore_seconds.append(time.perf_counter() - started)

    def forget(self, tensors: Iterable[Any]) -> None:
        """Leave these offloaded tensors where the caller re-pointed them; ``restore`` will not move them."""

        dropped = {id(tensor) for tensor in tensors}
        self._placed = [(tensor, device) for tensor, device in self._placed if id(tensor) not in dropped]
        for bucket in self._buckets:
            bucket.slots = [slot for slot in bucket.slots if id(slot.tensor) not in dropped]

    def _layout(self, tensors: Sequence[Any]) -> list[_Bucket]:
        buckets: dict[tuple[Any, Any], _Bucket] = {}
        for tensor in tensors:
            key = (tensor.device, tensor.dtype)
            bucket = buckets.get(key)
            if bucket is None:
                bucket = buckets[key] = _Bucket(tensor.device, tensor.dtype, [], 0)
            align = max(1, _ALIGN_BYTES // tensor.element_size())
            offset = -(-bucket.total // align) * align
            numel = tensor.numel()
            bucket.slots.append(
                _Slot(tensor, tensor.device, tuple(tensor.shape), offset, numel, getattr(tensor, "_version", None))
            )
            bucket.total = offset + numel
        return list(buckets.values())

    @staticmethod
    def _signature(bucket: _Bucket) -> tuple[tuple[int, int, int], ...]:
        return tuple((id(slot.tensor), slot.offset, slot.numel) for slot in bucket.slots)

    def _contiguous_source(self, bucket: _Bucket) -> Any:
        """The flat device buffer the bucket's tensors still view exactly (after a restore), else ``None``."""

        entry = self._device_flat.get((bucket.device, bucket.dtype))
        if entry is None:
            return None
        flat, signature = entry
        if signature != self._signature(bucket):
            return None
        base = flat.data_ptr()
        size = flat.element_size()
        for slot in bucket.slots:
            if slot.tensor.data_ptr() != base + slot.offset * size or not slot.tensor.is_contiguous():
                return None
        return flat

    def _flat_host(self, bucket: _Bucket) -> Any:
        key = (bucket.device, bucket.dtype)
        host = self._host.get(key)
        if host is None or host.numel() < bucket.total:
            host = self._torch.empty(bucket.total, dtype=bucket.dtype, device="cpu", pin_memory=self._pin)
            self._host[key] = host
        return host

    def _copy_stream(self) -> Any:
        if self._stream is None:
            self._stream = self._torch.cuda.Stream()
        return self._stream

    def _offload_each(self) -> None:
        started = time.perf_counter()
        before = self._allocated_gib()
        tensors = list(self._accelerator_tensors())
        _require_disjoint_memory(tensors)
        staged = []
        host_buffers: dict[Any, Any] = {}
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
        self._record_offload(started, started, before, moved, len(staged))

    def _restore_each(self) -> None:
        started = time.perf_counter()
        for tensor, device in self._placed:
            tensor.data = tensor.data.to(device, non_blocking=self._pin)
        self._synchronize()
        self._placed = []
        self.offloaded = False
        self.statistics.restores += 1
        self.statistics.restore_seconds.append(time.perf_counter() - started)

    def _record_offload(self, started: float, blocking_started: float, before: float, moved: int, count: int) -> None:
        statistics = self.statistics
        statistics.offloads += 1
        statistics.offloaded_gib = moved / _GIB
        now = time.perf_counter()
        statistics.offload_seconds.append(now - started)
        statistics.offload_blocking_seconds.append(now - blocking_started)
        statistics.allocated_before_offload_gib.append(before)
        statistics.allocated_after_offload_gib.append(self._allocated_gib())
        statistics.reserved_after_offload_gib.append(self._reserved_gib())
        if statistics.offloads == 1 and self._context is not None:
            self._context.event(
                "trainer_parameter_offload_started",
                {
                    "parameter_offload": self.parameters,
                    "optimizer_offload": self.optimizer_state,
                    "tensors": count,
                    "offloaded_gib": round(statistics.offloaded_gib, 4),
                    "trainer_allocated_before_gib": round(before, 4),
                    "trainer_allocated_after_gib": round(statistics.allocated_after_offload_gib[-1], 4),
                    "pinned_host_buffers": self._pin,
                    "bucketed": self._bucketed,
                },
            )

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
                else:
                    offload.begin()  # overlap the device-to-host copies with the weights wake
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
                else:
                    offload.begin()  # overlap the device-to-host copies with the weights wake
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


def _require_disjoint_memory(tensors: Sequence[Any]) -> None:
    """Refuse tensors whose device memory overlaps: moving them separately would silently untie them.

    Tied weights must be one ``Parameter``; views into one flat buffer at disjoint offsets (as ``restore`` makes) are
    fine.
    """

    spans = []
    for tensor in tensors:
        size = tensor.numel() * tensor.element_size()
        if size == 0:
            continue
        start = tensor.data_ptr()
        spans.append((start, start + size))
    spans.sort()
    for (_start, end), (next_start, _next_end) in zip(spans, spans[1:], strict=False):
        if next_start < end:
            raise RuntimeError(
                "trainer offload found two tensors sharing device memory; moving them separately would untie them "
                "(tied weights must share one Parameter)"
            )


def _none() -> None:
    return None


__all__ = [
    "OffloadStatistics",
    "TrainerOffload",
    "parameter_offload_trainer_type",
    "restores_kv_cache",
]
