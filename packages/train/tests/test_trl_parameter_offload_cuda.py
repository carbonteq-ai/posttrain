"""Bucketed, stream-overlapped trainer offload on a real CUDA device."""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU"),
]


def _trainer() -> tuple[Any, Any]:
    from torch import nn

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(256, 512), nn.Linear(512, 256)).cuda().to(torch.bfloat16)
    model[0].weight.requires_grad_(False)
    model[1].float()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    loss = model[1](model[0](torch.ones(4, 256, device="cuda", dtype=torch.bfloat16)).float()).sum()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return model, optimizer


def test_round_trips_are_bit_identical_and_become_one_dma_per_dtype() -> None:
    from posttrain.train.backends.trl.parameter_offload import TrainerOffload

    model, optimizer = _trainer()
    offload = TrainerOffload(torch, parameters=True, optimizer_state=True)
    offload.track(lambda: (model,), lambda: optimizer)
    weight = model[0].weight
    for _cycle in range(3):
        expected = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        offload.offload()
        assert all(p.device.type == "cpu" for p in model.parameters())
        assert weight.is_pinned()
        offload.restore()
        torch.cuda.synchronize()
        assert model[0].weight is weight
        assert all(torch.equal(tensor, expected[name]) for name, tensor in model.state_dict().items())
    # After a restore the tensors of one dtype view a single device allocation, so the next copy is one DMA.
    offload.begin()
    assert all(offload._contiguous_source(bucket) is not None for bucket in offload._buckets)  # noqa: SLF001
    offload.offload()
    offload.restore()
    assert {str(b.dtype) for b in offload._buckets} == {"torch.bfloat16", "torch.float32"}  # noqa: SLF001


def test_a_tensor_changed_after_begin_is_copied_again() -> None:
    from posttrain.train.backends.trl.parameter_offload import TrainerOffload

    model, optimizer = _trainer()
    offload = TrainerOffload(torch, parameters=True, optimizer_state=False)
    offload.track(lambda: (model,), lambda: optimizer)
    offload.begin()
    with torch.no_grad():
        model[1].weight.add_(1.0)  # an optimizer step between the weights wake and the KV-cache wake
    expected = model[1].weight.detach().clone()
    offload.offload()
    assert torch.equal(model[1].weight, expected.cpu())
    offload.restore()
    assert torch.equal(model[1].weight, expected)
