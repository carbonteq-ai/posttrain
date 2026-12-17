"""On-policy distillation on TRL's main ``DistillationTrainer``.

The trainer matches the student to the teacher's full next-token distribution (``beta`` 1 is the reverse KL) in
memory-bounded chunks, and never reads the log-probs the rollout engine recorded. TRL rolls out with its own tool
loop and engine; the subclass here replaces both with Posttrain's environment rollouts and the fork's engine, which
can sync a LoRA adapter.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any


def distribution_distillation_trainer_type(
    parent: type[Any],
    engine_type: Callable[..., Any],
    engine_arguments: Mapping[str, Any],
    rollout: Callable[..., dict[str, Any]],
    *,
    num_generations: int,
) -> type[Any]:
    """``parent`` (TRL's ``DistillationTrainer``) sampling through ``rollout`` and an ``engine_type`` engine."""

    class DistributionDistillationTrainer(parent):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.vllm_generation = engine_type(
                model=self.model,
                accelerator=self.accelerator,
                processing_class=self.processing_class,
                max_num_seqs=self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                min_p=self.min_p,
                repetition_penalty=self.repetition_penalty,
                max_completion_length=self.max_completion_length,
                # The loss ignores them, but environment traces record every sampled token's log-prob.
                logprobs=0,
                generation_kwargs=self.args.generation_kwargs,
                **engine_arguments,
            )
            self._last_synced_step = -1
            self._rollout_inputs: list[dict[str, Any]] = []

        def _get_train_sampler(self, dataset: Any = None) -> Any:
            """TRL samples each prompt once; give every prompt ``num_generations`` rollouts in the same update."""

            sampler = super()._get_train_sampler(dataset)
            return type(sampler)(
                data_source=dataset if dataset is not None else self.train_dataset,
                mini_repeat_count=num_generations,
                batch_size=sampler.batch_size // num_generations,
                repeat_count=sampler.repeat_count,
                shuffle=sampler.shuffle,
                seed=sampler.seed,
            )

        def _generate_and_score_completions(self, inputs: list[dict[str, Any]]) -> dict[str, Any]:
            self._rollout_inputs = inputs  # TRL passes only the prompts on to _generate
            return super()._generate_and_score_completions(inputs)

        def _generate(self, prompts: list[Any]) -> tuple[Any, Any, Any, None, list[Any]]:
            output = self._run_rollouts(prompts)
            sampled = [[int(value) for value in row] for row in output["completion_loss_mask"]]
            return output["prompt_ids"], output["completion_ids"], sampled, None, []

        def _run_rollouts(self, prompts: list[Any]) -> dict[str, Any]:
            return rollout(prompts, self, inputs=self._rollout_inputs)

        def _generate_single_turn(
            self, prompt_ids: list[list[int]], images: Any = None, multimodal_fields: Any = None
        ) -> tuple[list[list[int]], list[list[float]]]:
            """One environment turn, for the policy generator: (token ids, sampled log-probs) per prompt."""

            if images is not None or multimodal_fields:
                raise NotImplementedError("distillation rollouts are text only")
            if self.state.global_step != self._last_synced_step:
                self.vllm_generation.sync_weights()
                self._last_synced_step = self.state.global_step
            _, completion_ids, logprobs, _, _ = self.vllm_generation.generate(
                prompts=prompt_ids, images=None, num_generations=1
            )
            return completion_ids, [[float(token[0]) for token in row] for row in logprobs]

    return DistributionDistillationTrainer


__all__ = ["distribution_distillation_trainer_type"]
