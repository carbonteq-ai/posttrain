"""The IW-OPD advantage compares teacher and student over the same, full vocabulary."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from posttrain.train.backends.trl.distillation import _trainer_logprob_advantage_type


def test_rollout_logprobs_are_withheld_from_the_loss() -> None:
    class Parent:
        def _compute_iw_opd_loss(self, student_logits: Any, *, labels: Any, rollout_logprobs: Any = None) -> Any:
            return student_logits, labels, rollout_logprobs

    trainer = _trainer_logprob_advantage_type(Parent)()

    assert trainer._compute_iw_opd_loss("logits", labels="labels", rollout_logprobs="vllm") == (
        "logits",
        "labels",
        None,
    )


@pytest.fixture
def batch() -> dict[str, Any]:
    """Sampled tokens with the log-probs vLLM records for them under top-k 3: normalized over three tokens."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 32)
    kept, tokens = logits.topk(3, dim=-1)
    choice = torch.randint(3, (2, 6, 1))
    labels = tokens.gather(-1, choice).squeeze(-1)
    labels[1, 4:] = -100
    return {
        "student_logits": logits,
        "completion_tokens": tokens.gather(-1, choice).squeeze(-1),
        "labels": labels,
        "rollout_logprobs": torch.log_softmax(kept, dim=-1).gather(-1, choice).squeeze(-1),
    }


def _loss(trainer_type: type[Any], batch: dict[str, Any], teacher_logits: Any) -> tuple[Any, float, Any]:
    import torch

    trainer = object.__new__(trainer_type)
    trainer.temperature, trainer.iw_opd_gamma, trainer.iw_opd_epsilon = 1.0, 0.5, 1e-6
    trainer.model = SimpleNamespace(training=True)
    trainer._metrics = {"train": {f"iw_opd/{name}": [] for name in METRICS}}
    student = batch["student_logits"].clone().requires_grad_()
    teacher = torch.log_softmax(teacher_logits, dim=-1).gather(-1, batch["completion_tokens"].unsqueeze(-1)).squeeze(-1)
    loss = trainer._compute_iw_opd_loss(**{**batch, "student_logits": student}, teacher_actual_logprobs=teacher)
    loss.backward()
    return loss, trainer._metrics["train"]["iw_opd/mean_advantage"][0], student.grad


METRICS = ("mean_advantage", "mean_abs_advantage", "mean_weight", "min_weight", "max_weight")


def test_a_model_teaching_itself_gets_no_signal(batch: dict[str, Any]) -> None:
    iw_opd = pytest.importorskip("trl.experimental.iw_opd")

    _, biased, _ = _loss(iw_opd.IWOPDTrainer, batch, batch["student_logits"])
    loss, advantage, gradient = _loss(
        _trainer_logprob_advantage_type(iw_opd.IWOPDTrainer), batch, batch["student_logits"]
    )

    assert biased < -0.1  # what TRL does with vLLM's log-probs: every sampled token is pushed down
    assert advantage == 0.0
    assert loss.item() == 0.0
    assert not gradient.any()


def test_a_different_teacher_still_trains_the_student(batch: dict[str, Any]) -> None:
    iw_opd = pytest.importorskip("trl.experimental.iw_opd")
    import torch

    teacher_logits = batch["student_logits"] + torch.randn(2, 6, 32)
    rows = (torch.log_softmax(logits, dim=-1) for logits in (teacher_logits, batch["student_logits"]))
    tokens = batch["completion_tokens"].unsqueeze(-1)
    teacher, student = (row.gather(-1, tokens).squeeze(-1) for row in rows)
    valid = batch["labels"] != -100
    advantages = torch.where(valid, teacher - student, 0.0)
    size = advantages.abs()
    weights = 1.0 + 0.5 * (1.0 - (size.cumsum(1) - size) / size.sum(1, keepdim=True))

    loss, _, gradient = _loss(_trainer_logprob_advantage_type(iw_opd.IWOPDTrainer), batch, teacher_logits)

    assert loss.item() == pytest.approx((-(student * weights * advantages)[valid]).sum().item() / valid.sum().item())
    assert gradient[valid].any()
    assert not gradient[~valid].any()
