"""TRL trainer offload around a colocated vLLM engine, with a fake torch (no GPU needed)."""

from __future__ import annotations

import asyncio
import itertools
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from posttrain.common import ExecutionTarget, InferenceBinding, JsonValue
from posttrain.common.variants import QWEN_35_2B
from posttrain.train import (
    FullParameterUpdate,
    LoRAUpdate,
    QLoRAUpdate,
    TrainingBinding,
    TrainingParallelism,
    TrainingRuntime,
)
from posttrain.train.backends.trl.parameter_offload import (
    TrainerOffload,
    parameter_offload_trainer_type,
    restores_kv_cache,
)
from posttrain.train.profiles import QWEN35_THINKING_RENDERER
from posttrain.train.requests import _validate_trainer_offload

_POINTERS = itertools.count(1)


class FakeStorage:
    def __init__(self, pointer: int, nbytes: int) -> None:
        self._pointer, self._nbytes = pointer, nbytes

    def data_ptr(self) -> int:
        return self._pointer

    def nbytes(self) -> int:
        return self._nbytes


class FakeTensor:
    """Holds values and a device; ``.data`` is the tensor itself, as for torch tensors, and is reassignable."""

    def __init__(self, values: list[float], device: str = "cuda:0", *, storage: int | None = None) -> None:
        self.values = list(values)
        self.device = SimpleNamespace(type=device.split(":", 1)[0], name=device)
        self.shape = (len(values),)
        self.dtype = "bf16"
        self.grad: FakeTensor | None = None
        self.pinned = False
        self._storage = storage if storage is not None else next(_POINTERS)
        self.copies = 0

    @property
    def data(self) -> FakeTensor:
        return self

    @data.setter
    def data(self, other: FakeTensor) -> None:
        self.values, self.device, self._storage, self.pinned = other.values, other.device, other._storage, other.pinned

    @property
    def nbytes(self) -> int:
        return 2 * len(self.values)

    def copy_(self, source: FakeTensor, non_blocking: bool = False) -> FakeTensor:
        del non_blocking
        self.values = list(source.values)
        self.copies += 1
        return self

    def to(self, device: Any, non_blocking: bool = False) -> FakeTensor:
        del non_blocking
        return FakeTensor(self.values, device.name if hasattr(device, "name") else str(device))

    def numel(self) -> int:
        return len(self.values)

    def element_size(self) -> int:
        return 2

    def data_ptr(self) -> int:
        return self._storage << 20

    def untyped_storage(self) -> FakeStorage:
        return FakeStorage(self._storage, self.nbytes)


class FakeCuda:
    def __init__(self, registry: list[FakeTensor]) -> None:
        self.registry = registry
        self.synchronized = 0
        self.emptied = 0

    def is_available(self) -> bool:
        return True

    def synchronize(self) -> None:
        self.synchronized += 1

    def empty_cache(self) -> None:
        self.emptied += 1

    def memory_allocated(self) -> int:
        return sum(tensor.nbytes for tensor in self.registry if tensor.device.type == "cuda")

    def memory_reserved(self) -> int:
        return self.memory_allocated()


class FakeTorch:
    Tensor = FakeTensor

    def __init__(self, registry: list[FakeTensor]) -> None:
        self.cuda = FakeCuda(registry)
        self.host_buffers: list[FakeTensor] = []

    def empty_like(self, tensor: FakeTensor, *, device: str, pin_memory: bool) -> FakeTensor:
        host = FakeTensor([0.0] * len(tensor.values), device)
        host.pinned = pin_memory
        self.host_buffers.append(host)
        return host


class FakeModule:
    def __init__(self, parameters: list[FakeTensor], buffers: list[FakeTensor] | None = None) -> None:
        self._parameters, self._buffers = parameters, buffers or []

    def parameters(self) -> list[FakeTensor]:
        return self._parameters

    def buffers(self) -> list[FakeTensor]:
        return self._buffers


def _setup(**options: Any) -> tuple[FakeTorch, FakeModule, Any, TrainerOffload, list[FakeTensor]]:
    weight, bias, rotary = FakeTensor([1.0, 2.0, 3.0]), FakeTensor([0.5]), FakeTensor([9.0, 9.0])
    weight.grad = FakeTensor([0.1, 0.2, 0.3])
    exp_avg = FakeTensor([4.0, 4.0, 4.0])
    step = FakeTensor([7.0], "cpu")
    registry = [weight, bias, rotary, weight.grad, exp_avg, step]
    torch = FakeTorch(registry)
    module = FakeModule([weight, bias, weight], [rotary])  # the repeated weight stands for a tied parameter
    optimizer = SimpleNamespace(optimizer=SimpleNamespace(state={weight: {"exp_avg": exp_avg, "step": step}}))
    values = {"parameters": True, "optimizer_state": False, **options}
    offload = TrainerOffload(torch, **values)
    offload.track(lambda: (module,), lambda: optimizer)
    return torch, module, optimizer, offload, registry


def test_offload_moves_parameters_buffers_and_gradients_and_restores_them_unchanged() -> None:
    torch, module, optimizer, offload, registry = _setup()
    weight, bias, rotary, grad, exp_avg, _step = registry
    before = torch.cuda.memory_allocated()

    offload.offload()

    assert offload.offloaded
    assert {tensor.device.type for tensor in (weight, bias, rotary, grad)} == {"cpu"}
    assert weight.pinned and grad.pinned
    assert exp_avg.device.type == "cuda"  # optimizer state is not selected
    assert torch.cuda.memory_allocated() == exp_avg.nbytes
    assert torch.cuda.emptied == 1
    assert module.parameters()[0] is weight  # Parameter identity survives, so the optimizer still points at it

    offload.restore()

    assert not offload.offloaded
    assert torch.cuda.memory_allocated() == before
    assert [tensor.device.name for tensor in (weight, bias, rotary, grad)] == ["cuda:0"] * 4
    assert weight.values == [1.0, 2.0, 3.0] and grad.values == pytest.approx([0.1, 0.2, 0.3])
    assert optimizer.optimizer.state[weight]["exp_avg"] is exp_avg


def test_host_buffers_are_reused_and_offload_restore_are_idempotent() -> None:
    torch, _module, _optimizer, offload, registry = _setup()
    offload.offload()
    offload.offload()
    first = len(torch.host_buffers)
    offload.restore()
    offload.restore()
    registry[0].values = [5.0, 6.0, 7.0]  # an optimizer step changed the weight on the GPU
    offload.offload()

    assert len(torch.host_buffers) == first
    assert registry[0].values == [5.0, 6.0, 7.0] and registry[0].device.type == "cpu"
    assert offload.statistics.offloads == 2 and offload.statistics.restores == 1


def test_optimizer_state_moves_only_when_selected_and_through_accelerate_wrapper() -> None:
    _torch, _module, _optimizer, offload, registry = _setup(parameters=False, optimizer_state=True)
    weight, _bias, _rotary, _grad, exp_avg, step = registry

    offload.offload()

    assert exp_avg.device.type == "cpu"
    assert weight.device.type == "cuda"
    assert step.device.type == "cpu" and step.copies == 0  # already on CPU: untouched
    offload.restore()
    assert exp_avg.device.type == "cuda" and exp_avg.values == [4.0, 4.0, 4.0]


def test_failed_copy_leaves_every_tensor_on_the_device() -> None:
    torch, _module, _optimizer, offload, registry = _setup()

    calls = 0
    original = torch.empty_like

    def failing(tensor: FakeTensor, *, device: str, pin_memory: bool) -> FakeTensor:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("pinned host allocation failed")
        return original(tensor, device=device, pin_memory=pin_memory)

    torch.empty_like = failing  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="pinned host allocation failed"):
        offload.offload()
    assert not offload.offloaded
    assert all(tensor.device.type == "cuda" for tensor in registry[:5])


def test_tensors_sharing_a_storage_are_refused() -> None:
    first, second = FakeTensor([1.0], storage=99), FakeTensor([2.0], storage=99)
    torch = FakeTorch([first, second])
    offload = TrainerOffload(torch, parameters=True, optimizer_state=False)
    offload.track(lambda: (FakeModule([first, second]),))
    with pytest.raises(RuntimeError, match="sharing device memory"):
        offload.offload()
    assert first.device.type == "cuda"


def test_offload_requires_a_selection() -> None:
    with pytest.raises(ValueError, match="parameter or optimizer-state"):
        TrainerOffload(FakeTorch([]), parameters=False, optimizer_state=False)


class SyncEngine:
    """Records whether the trainer was resident at each transition, as vLLM's ``LLM`` would allocate."""

    def __init__(self, offload: TrainerOffload, log: list[tuple[str, Any, bool]]) -> None:
        self._offload, self.log = offload, log

    def wake_up(self, tags: list[str] | None = None) -> None:
        self.log.append(("wake", tags, self._offload.offloaded))

    def sleep(self, level: int = 1) -> None:
        self.log.append(("sleep", level, self._offload.offloaded))


def test_sync_engine_hooks_offload_before_kv_wake_and_restore_after_sleep() -> None:
    _torch, _module, _optimizer, offload, registry = _setup()
    log: list[tuple[str, Any, bool]] = []
    engine = SyncEngine(offload, log)
    offload.bind_engine(engine)

    engine.wake_up(tags=["weights"])  # weight sync reads the trainer: it stays on the GPU
    assert registry[0].device.type == "cuda"
    engine.wake_up(tags=["kv_cache"])
    engine.sleep(level=1)
    engine.wake_up()  # close-time wake of everything

    assert log == [
        ("wake", ["weights"], False),
        ("wake", ["kv_cache"], True),  # the trainer left before vLLM allocated its KV cache
        ("sleep", 1, True),  # and returns only after vLLM released it
        ("wake", None, True),
    ]
    assert offload.offloaded
    with pytest.raises(RuntimeError, match="already has a trainer offload"):
        offload.bind_engine(engine)


def test_async_engine_hooks_follow_the_same_order() -> None:
    _torch, _module, _optimizer, offload, _registry = _setup()
    log: list[tuple[str, Any, bool]] = []

    class AsyncEngine:
        async def wake_up(self, tags: list[str] | None = None) -> None:
            log.append(("wake", tags, offload.offloaded))

        async def sleep(self, level: int = 1) -> None:
            log.append(("sleep", level, offload.offloaded))

    engine = AsyncEngine()
    offload.bind_engine(engine)

    async def rounds() -> None:
        await engine.wake_up(tags=["weights"])
        await engine.wake_up(tags=["kv_cache"])
        await engine.sleep(level=1)

    asyncio.run(rounds())
    assert log == [("wake", ["weights"], False), ("wake", ["kv_cache"], True), ("sleep", 1, True)]
    assert not offload.offloaded


def test_engine_without_sleep_mode_is_rejected() -> None:
    _torch, _module, _optimizer, offload, _registry = _setup()
    with pytest.raises(TypeError, match="sleep mode"):
        offload.bind_engine(SimpleNamespace(generate=lambda: None))


@pytest.mark.parametrize(("tags", "expected"), [(None, True), (["kv_cache"], True), (["weights"], False)])
def test_kv_cache_wake_detection(tags: list[str] | None, expected: bool) -> None:
    assert restores_kv_cache(tags) is expected


def test_trainer_type_builds_the_engine_with_the_trainer_offloaded() -> None:
    _torch, module, _optimizer, offload, registry = _setup()
    log: list[tuple[str, Any, bool]] = []
    seen: dict[str, Any] = {}

    class FakeGRPOTrainer:
        def __init__(self, *, model: Any, args: Any = None) -> None:
            del args
            seen["resident_at_engine_start"] = model.parameters()[0].device.type
            self.model = model
            self.ref_model = None
            self.optimizer = None
            self.vllm_generation = SimpleNamespace(llm=SyncEngine(offload, log))
            self.vllm_generation.llm.sleep(level=1)  # TRL sleeps the engine after constructing it

    trainer = parameter_offload_trainer_type(FakeGRPOTrainer, offload)(model=module)

    assert seen["resident_at_engine_start"] == "cpu"
    assert registry[0].device.type == "cuda"  # back for the first update's forward
    trainer.vllm_generation.llm.wake_up(tags=["kv_cache"])
    assert log[-1] == ("wake", ["kv_cache"], True)
    summary = offload.emit_summary()
    assert summary["offloads"] == 2 and summary["restores"] == 1
    assert summary["offloaded_gib"] == pytest.approx(sum(t.nbytes for t in registry[:4]) / 1024**3, abs=1e-4)


def test_trainer_type_requires_a_batch_colocated_engine() -> None:
    _torch, module, _optimizer, offload, _registry = _setup()

    class ServerTrainer:
        def __init__(self, *, model: Any) -> None:
            self.model = model
            self.vllm_generation = SimpleNamespace(llm=None)

    with pytest.raises(RuntimeError, match="colocated vLLM engine in batch request mode"):
        parameter_offload_trainer_type(ServerTrainer, offload)(model=module)


def _target() -> ExecutionTarget:
    return ExecutionTarget("targets/local-cuda-8gb", "1", "nvidia-cuda", 8, {"world_size": 1})


def _training(update: Any = None, backend: str = "trl@1.20.0.dev3", **runtime: Any) -> TrainingBinding:
    return TrainingBinding(
        "training/qwen3.5-offload-test@1",
        "1",
        backend,
        QWEN35_THINKING_RENDERER,
        update or LoRAUpdate(),
        _target(),
        TrainingParallelism(),
        TrainingRuntime(devices_per_node=1, **{"parameter_offload": True, **runtime}),
    )


def _rollout(**engine: JsonValue) -> InferenceBinding:
    values: dict[str, JsonValue] = {"mode": "colocate", "sleep_during_optimization": True, **engine}
    return InferenceBinding(
        "inference/qwen3.5-offload-rollout@1",
        "1",
        QWEN_35_2B,
        "vllm@0.35.0.post1",
        QWEN_35_2B.renderer_contract,
        values,
        {"max_tokens": 256},
        _target(),
        ("rollout",),
    )


def test_offload_validation_admits_colocated_sleeping_batch_rollouts() -> None:
    _validate_trainer_offload("GRPO", _training(), _rollout())
    _validate_trainer_offload("GRPO", _training(FullParameterUpdate(), optimizer_offload=True), _rollout())
    _validate_trainer_offload("GRPO", _training(parameter_offload=False, optimizer_offload=True), _rollout())
    # Self-distillation's engine always sleeps between rounds and has no batch request mode.
    _validate_trainer_offload(
        "self-distillation", _training(), _rollout(sleep_during_optimization=False), batch_requests=False
    )
    # Without the opt-in, or on veRL (which owns its FSDP offload), nothing is checked here.
    _validate_trainer_offload("SFT", _training(parameter_offload=False), None)
    _validate_trainer_offload("GRPO", _training(backend="verl@abc"), _rollout(mode="server"))


@pytest.mark.parametrize(
    ("training", "rollout", "message"),
    [
        (_training(), None, "has none"),
        (_training(), _rollout(mode="server"), "mode: colocate"),
        (_training(), _rollout(sleep_during_optimization=False), "sleep_during_optimization: true"),
        (_training(), _rollout(request_mode="async"), "batch request mode only"),
        (_training(QLoRAUpdate()), _rollout(), "QLoRA"),
        (_training(), _rollout(tensor_parallel_size=2), "one trainer process"),
        (_training(nodes=2), _rollout(), "one trainer process"),
    ],
)
def test_offload_validation_rejects_unsupported_selections(
    training: TrainingBinding, rollout: InferenceBinding | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _validate_trainer_offload("GRPO", training, rollout)


def test_offload_validation_runs_when_a_request_is_built() -> None:
    from posttrain.data import RolloutDataset, RolloutExample
    from posttrain.train import SelfDistillationRequest, SelfDistillationSettings, TrainingLoop

    settings = SelfDistillationSettings(
        "qwen3.5/self-distill-offload-test@1",
        loop=TrainingLoop(max_steps=2, max_length=1024, learning_rate=2e-5),
        num_prompts_per_round=2,
        num_generations=2,
        max_prompt_length=512,
        max_completion_length=256,
        episodes_per_step=4,
    )
    bridge = SimpleNamespace(
        dataset=RolloutDataset("offload-test", "a" * 40, (RolloutExample("task/0", "Task 0", {}),))
    )
    training = replace(_training(), renderer=QWEN35_THINKING_RENDERER)

    def build(**engine: JsonValue) -> SelfDistillationRequest:
        return SelfDistillationRequest(
            policy=QWEN_35_2B,
            bridge=bridge,  # type: ignore[arg-type]
            settings=settings,
            environment=SimpleNamespace(id="envs/offload-test", revision="a" * 40),  # type: ignore[arg-type]
            training=training,
            inference=_rollout(**engine),
        )

    assert build().training.runtime.parameter_offload
    with pytest.raises(ValueError, match="mode: colocate"):
        build(mode="server")
