"""Distillation on TRL's DistillationTrainer: the same objective as IW-OPD, on every sampled turn and nothing else."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from posttrain.train.backends.trl.distribution_distillation import distribution_distillation_trainer_type

VOCAB, WIDTH = 13, 5


def test_gradient_is_iw_opds_expected_gradient_without_position_weights() -> None:
    """IW-OPD scores one sampled token; averaged over what the student could sample, it is the full reverse KL."""
    torch = pytest.importorskip("torch")
    iw_opd = pytest.importorskip("trl.experimental.iw_opd")
    from trl.trainer.distillation_trainer import _chunked_divergence_loss

    torch.manual_seed(0)
    hidden = torch.randn(1, 4, WIDTH, dtype=torch.float64)
    student_head, teacher_head = (torch.randn(VOCAB, WIDTH, dtype=torch.float64) for _ in range(2))
    teacher_hidden = torch.randn(1, 4, WIDTH, dtype=torch.float64)
    mask = torch.tensor([[1, 1, 0, 1]])
    temperature = 0.8

    full = hidden.clone().requires_grad_()
    _chunked_divergence_loss(full, teacher_hidden, student_head, teacher_head, mask, 1.0, temperature=temperature)[
        0
    ].backward()

    trainer = object.__new__(iw_opd.IWOPDTrainer)
    trainer.temperature, trainer.iw_opd_gamma, trainer.iw_opd_epsilon = temperature, 0.0, 1e-8
    trainer.model = SimpleNamespace(training=True)
    names = ("mean_advantage", "mean_abs_advantage", "mean_weight", "min_weight", "max_weight")
    trainer._metrics = {"train": {f"iw_opd/{name}": [] for name in names}}
    teacher = torch.log_softmax(teacher_hidden @ teacher_head.T / temperature, dim=-1)
    sampled = hidden.clone().requires_grad_()
    expected = torch.zeros((), dtype=torch.float64)
    for position in mask[0].nonzero().flatten().tolist():
        logits = sampled[:, position : position + 1] @ student_head.T
        probabilities = torch.softmax(logits / temperature, dim=-1)[0, 0].detach()
        for token in range(VOCAB):
            tokens = torch.tensor([[token]])
            loss = trainer._compute_iw_opd_loss(
                logits, tokens, tokens, teacher[:, position : position + 1, token], None, num_items_in_batch=1
            )
            expected = expected + probabilities[token] * loss
    (expected / mask.sum()).backward()

    assert torch.allclose(full.grad, sampled.grad, atol=1e-6)
    assert full.grad[0, 0].abs().max() > 1e-3
    assert not full.grad[0, 2].any()


def _trainer(rollout: Any) -> Any:
    torch = pytest.importorskip("torch")
    distillation = pytest.importorskip("trl.trainer.distillation_trainer")
    trainer_type = distribution_distillation_trainer_type(
        distillation.DistillationTrainer, object, {}, rollout, num_generations=2
    )
    trainer = object.__new__(trainer_type)
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"), gather=lambda value: value)
    trainer.model = SimpleNamespace(training=True)
    trainer._tokenizer = SimpleNamespace(pad_token_id=0)
    trainer._multi_teacher, trainer._is_vlm, trainer.log_completions = False, False, False
    trainer.environment_factories, trainer.environments, trainer.tools = None, None, []
    trainer._env_reward_types, trainer.pad_to_multiple_of = [], None
    return trainer


def test_every_sampled_turn_is_trained_and_tool_tokens_are_not() -> None:
    end_of_turn, seen = 9, []

    def rollout(prompts: list[Any], trainer: Any, *, inputs: list[dict[str, Any]]) -> dict[str, Any]:
        seen.extend(row["example_id"] for row in inputs)
        return {
            "prompt_ids": [[1, 2], [1]],
            "completion_ids": [[3, end_of_turn, 5, 6, 7, end_of_turn], [4, end_of_turn]],
            "completion_loss_mask": [[True, True, False, False, True, True], [True, True]],
        }

    row = {"prompt": [{"role": "user", "content": "q"}]}
    batch = _trainer(rollout)._generate_and_score_completions([{**row, "example_id": "a"}, {**row, "example_id": "b"}])

    trained = (batch["completion_mask"] * batch["tool_mask"]).tolist()
    assert trained == [[1, 1, 0, 0, 1, 1], [1, 1, 0, 0, 0, 0]]
    assert batch["num_items_in_batch"] == 6
    assert seen == ["a", "b"]


def test_each_prompt_gets_its_rollouts_in_one_update() -> None:
    trainer = _trainer(None)
    trainer.args = SimpleNamespace(per_device_train_batch_size=1, gradient_accumulation_steps=4, seed=0)
    trainer.accelerator.num_processes = 1
    trainer.shuffle_dataset = True
    trainer.train_dataset = list(range(6))

    order = list(trainer._get_train_sampler())

    updates = [order[i : i + 4] for i in range(0, len(order), 16)]
    assert len(updates) == 3
    assert all(update[0] == update[1] != update[2] == update[3] for update in updates)
    assert sorted(index for update in updates for index in update[::2]) == list(range(6))
