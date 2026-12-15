from __future__ import annotations

import sys
import types
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest
from posttrain.common import (
    CatalogRef,
    EventObservation,
    ExecutionTarget,
    InferenceBinding,
    JsonValue,
    LocalArtifactRef,
    MetricBatchObservation,
    MetricObservation,
    ProducedArtifact,
    RunContext,
    TraceFactUpdateObservation,
    TraceObservation,
)
from posttrain.common.variants import QWEN_35_2B
from posttrain.data import RolloutDataset, RolloutExample
from posttrain.train import (
    LoRAUpdate,
    QLoRAUpdate,
    SelfDistillationEpisode,
    SelfDistillationRequest,
    SelfDistillationSettings,
    TeacherView,
    TrainingBinding,
    TrainingLoop,
    TrainingParallelism,
    TrainingRuntime,
    outcome_teacher_context,
    resolve_teacher_context_provider,
    self_distill,
)
from posttrain.train.api import _prepare_interruption_recovery
from posttrain.train.backends.common import BackendTrainingResult
from posttrain.train.backends.trl.self_distillation import (
    episodes_from_rollouts,
    round_examples,
    sdpo_config,
    trl_training_episodes,
)
from posttrain.train.backends.trl.self_distillation_checkpoints import latest_complete_checkpoint
from posttrain.train.catalog_schema import decode_training_selection
from posttrain.train.online_rl import EnvironmentRollout, PolicySampling, PolicyTurnRequest, PolicyTurnResult
from posttrain.train.profiles import QWEN35_THINKING_RENDERER
from posttrain.train.results import TrainingSummary
from posttrain.train.self_distillation import (
    OUTCOME_HEADER,
    ChainSegment,
    ExactTokenChain,
    TurnRecorder,
    no_teacher_context,
    teacher_views,
)


@dataclass
class Observer:
    events: list[EventObservation] = field(default_factory=list)
    metrics_seen: list[MetricBatchObservation] = field(default_factory=list)
    artifacts: list[ProducedArtifact] = field(default_factory=list)
    traces: list[TraceObservation] = field(default_factory=list)

    def event(self, observation: EventObservation) -> None:
        self.events.append(observation)

    def metric(self, observation: MetricObservation) -> None:
        self.metrics_seen.append(MetricBatchObservation({observation.name: observation.value}, observation.step))

    def metrics(self, observation: MetricBatchObservation) -> None:
        self.metrics_seen.append(observation)

    def trace(self, observation: TraceObservation) -> None:
        self.traces.append(observation)

    def trace_fact_update(self, observation: TraceFactUpdateObservation) -> None:
        del observation

    def artifact(self, artifact: ProducedArtifact) -> None:
        self.artifacts.append(artifact)


@dataclass(frozen=True)
class FakeEnvironment:
    id: str = "envs/tool-agent-train"
    revision: str = "a" * 40


@dataclass
class FakeBridge:
    dataset: RolloutDataset = field(
        default_factory=lambda: RolloutDataset(
            "tool-agent-self-distill-v1",
            "a" * 40,
            tuple(RolloutExample(f"task/{index}", f"Task {index}", {"task_index": index}) for index in range(3)),
        )
    )

    async def run(self, batch, generator):  # pragma: no cover - the fake backend never collects
        del batch, generator
        return ()

    def finalize(self) -> tuple[ProducedArtifact, ...]:
        return ()


def _target(identifier: str) -> ExecutionTarget:
    return ExecutionTarget(identifier, "1", "nvidia-cuda", 8, {"world_size": 1})


def _settings(**overrides: object) -> SelfDistillationSettings:
    values: dict[str, object] = {
        "loop": TrainingLoop(max_steps=2, max_length=1024, learning_rate=2e-5),
        "num_prompts_per_round": 2,
        "num_generations": 2,
        "max_prompt_length": 512,
        "max_completion_length": 256,
        "episodes_per_step": 4,
    }
    values.update(overrides)
    return SelfDistillationSettings("qwen3.5/self-distill-test@1", **values)  # type: ignore[arg-type]


def _request(settings: SelfDistillationSettings | None = None, update=None) -> SelfDistillationRequest:
    policy = QWEN_35_2B
    training = TrainingBinding(
        "training/qwen3.5-self-distill-test@1",
        "1",
        "trl@1.20.0",
        QWEN35_THINKING_RENDERER,
        update or LoRAUpdate(),
        _target("targets/local-cuda-8gb"),
        TrainingParallelism(),
        TrainingRuntime(),
    )
    engine: dict[str, JsonValue] = {"mode": "colocate", "gpu_memory_utilization": 0.3, "max_model_len": 1024}
    inference = InferenceBinding(
        "inference/qwen3.5-self-distill-rollout@1",
        "1",
        policy,
        "vllm@0.35.0",
        policy.renderer_contract,
        engine,
        {"max_tokens": 256, "temperature": 1.0, "top_p": 1.0},
        _target("targets/local-cuda-8gb"),
        ("rollout",),
    )
    return SelfDistillationRequest(
        policy=policy,
        bridge=FakeBridge(),
        settings=settings or _settings(),
        environment=FakeEnvironment(),
        training=training,
        inference=inference,
    )


def _chain(first_user: str = "Send a greeting.") -> ExactTokenChain:
    return ExactTokenChain(
        (
            ChainSegment("context", (1, 2, 3)),
            ChainSegment("action", (10, 11), (-0.1, -0.2)),
            ChainSegment("context", (20, 21), messages=({"role": "tool", "content": "ok"},)),
            ChainSegment("action", (12,), (-0.3,)),
        ),
        ({"role": "system", "content": "s"}, {"role": "user", "content": first_user}),
    )


def _episode(episode_id: str, reward: float, final_text: str = "", group: str = "g") -> SelfDistillationEpisode:
    return SelfDistillationEpisode(episode_id, "task/0", group, reward, False, _chain(), final_text)


def _context(workspace: Path, observer: Observer) -> RunContext:
    return RunContext(
        project_id="projects/agents",
        work_package_id="work-packages/agents-self-distill",
        run_id="runs/self-distill-smoke",
        job_kind="train.self_distill",
        job_definition_version="1",
        workspace=workspace,
        observer=observer,
    )


class TestSettings:
    def test_defaults_and_rounds(self) -> None:
        settings = _settings()
        assert settings.rounds == 2 and settings.episodes_per_round == 4
        assert settings.teacher == "ema" and settings.teacher_context == "outcome"

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"teacher_update_rate": 0.0}, "positive teacher_update_rate"),
            ({"teacher": "start"}, "0 for the frozen start teacher"),
            ({"teacher_thinking": "muted"}, "loss_tokens 'tail'"),
            ({"teacher_context": "not a provider"}, "package.module:callable"),
            ({"max_completion_length": 900}, "max_length"),
            ({"distillation_alpha": 1.5}, "distillation_alpha"),
            ({"untrained_call_parameters": ("body", "body")}, "untrained_call_parameters"),
            ({"untrained_call_parameters": (" body",)}, "untrained_call_parameters"),
        ],
    )
    def test_rejects_invalid(self, overrides: dict[str, object], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            _settings(**overrides)

    def test_frozen_start_teacher_and_muted_tail(self) -> None:
        settings = _settings(teacher="start", teacher_update_rate=0.0, teacher_thinking="muted", loss_tokens="tail")
        assert settings.teacher == "start"

    def test_catalog_decoding(self) -> None:
        decoded = decode_training_selection(
            CatalogRef("training", "training-settings/self-distill-project@1"),
            {
                "selection_type": "self-distillation-settings",
                "id": "qwen3.5-0.8b/self-distill-project@1",
                "loop": {"max_steps": 10, "max_length": 16384, "learning_rate": 2e-5},
                "num_prompts_per_round": 8,
                "num_generations": 1,
                "max_prompt_length": 8192,
                "max_completion_length": 2048,
                "teacher_context": "my_project.feedback:teacher_view",
                "teacher_thinking": "muted",
                "loss_tokens": "tail",
                "untrained_call_parameters": ["body", "subject"],
            },
            {},
        )
        assert isinstance(decoded, SelfDistillationSettings)
        assert decoded.rounds == 10 and decoded.teacher_context == "my_project.feedback:teacher_view"
        assert decoded.untrained_call_parameters == ("body", "subject")


class TestRequest:
    def test_valid_request(self) -> None:
        assert _request().policy.id == QWEN_35_2B.id

    def test_requires_rollout_purpose_and_lora(self) -> None:
        request = _request()
        with pytest.raises(ValueError, match="rollout purpose"):
            replace(request, inference=replace(request.inference, purpose=("eval",)))
        with pytest.raises(ValueError, match="LoRA update"):
            from posttrain.train import FullParameterUpdate

            _request(update=FullParameterUpdate())

    def test_qlora_is_accepted(self) -> None:
        assert _request(update=QLoRAUpdate()).training.update.kind == "qlora"

    def test_max_tokens_must_match(self) -> None:
        request = _request()
        with pytest.raises(ValueError, match="max_tokens"):
            replace(request, inference=replace(request.inference, sampling={"max_tokens": 64}))


class TestTeacherContext:
    def test_builtins_and_import(self) -> None:
        assert resolve_teacher_context_provider("none") is no_teacher_context
        assert resolve_teacher_context_provider("outcome") is outcome_teacher_context
        module = types.ModuleType("self_distill_test_provider")
        module.view = lambda episode, group, settings: TeacherView(first_message="x")  # type: ignore[attr-defined]
        sys.modules["self_distill_test_provider"] = module
        try:
            provider = resolve_teacher_context_provider("self_distill_test_provider:view")
            view = provider(_episode("e", 0.0), [], _settings())
            assert view is not None
            assert view.first_message == "x"
        finally:
            del sys.modules["self_distill_test_provider"]
        with pytest.raises(ValueError):
            resolve_teacher_context_provider("missing-colon")

    def test_outcome_uses_a_successful_sibling(self) -> None:
        failed, passed = _episode("a", 0.0), _episode("b", 1.0, final_text="Sent: hello alice")
        views = dict(
            (e.episode_id, v) for e, v in teacher_views([failed, passed], outcome_teacher_context, _settings())
        )
        assert views["a"] is not None and views["b"] is not None
        assert views["a"].first_message is not None and OUTCOME_HEADER in views["a"].first_message
        assert "did not pass" in views["a"].first_message and "Sent: hello alice" in views["a"].first_message
        assert views["a"].first_message.startswith("Send a greeting.")
        assert "That attempt passed" in (views["b"].first_message or "")
        assert "successful attempt" not in (views["b"].first_message or "")

    def test_outcome_without_successful_sibling(self) -> None:
        view = outcome_teacher_context(_episode("a", 0.0), [_episode("a", 0.0)], _settings())
        assert "successful attempt" not in (view.first_message or "")

    def test_teacher_view_validation(self) -> None:
        with pytest.raises(ValueError):
            TeacherView(notes={0: "x"})
        with pytest.raises(ValueError):
            TeacherView(weight=-1)


def _turn(prompt, messages, tail_start, completion, previous=None) -> tuple[PolicyTurnRequest, PolicyTurnResult]:
    request = PolicyTurnRequest(
        messages=tuple(messages),
        sampling=PolicySampling(max_tokens=16),
        tools=({"type": "function", "function": {"name": "send"}},),
        session_id="s",
        previous_prompt_ids=previous[0] if previous else (),
        previous_completion_ids=previous[1] if previous else (),
        tail_start=tail_start,
    )
    result = PolicyTurnResult(
        message={"role": "assistant", "content": "x"},
        prompt_ids=tuple(prompt),
        completion_ids=tuple(completion),
        completion_logprobs=tuple(-0.1 * (i + 1) for i in range(len(completion))),
        finish_reason="stop",
    )
    return request, result


class TestChains:
    def _rollout(self, trace_id="trace-0", prompt=(1, 2, 3)) -> EnvironmentRollout:
        return EnvironmentRollout(
            example_id="task/0",
            prompt_ids=prompt,
            completion_ids=(10, 11, 20, 21, 12),
            sampling_logprobs=(-0.1, -0.2, 0.0, 0.0, -0.1),
            env_mask=(True, True, False, False, True),
            reward=1.0,
            is_truncated=False,
            trace=TraceObservation("verifiers", trace_id, {}),
        )

    def test_recorded_turns_become_an_exact_chain(self) -> None:
        recorder = TurnRecorder()
        first = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        tool = {"role": "tool", "content": "ok"}
        recorder.record(*_turn((1, 2, 3), first, 0, (10, 11)))
        recorder.record(
            *_turn(
                (1, 2, 3, 10, 11, 20, 21),
                [*first, {"role": "assistant", "content": "x"}, tool],
                3,
                (12,),
                previous=((1, 2, 3), (10, 11)),
            )
        )
        chain = recorder.chain_for(self._rollout())
        assert isinstance(chain, ExactTokenChain)
        assert [s.kind for s in chain.segments] == ["context", "action", "context", "action"]
        assert chain.segments[2].messages == (tool,)
        assert chain.segments[1].logprobs == (-0.1, -0.2)
        assert chain.first_messages[1]["content"] == "u" and chain.turns == 2
        exported = chain.as_dict("trace-0")
        assert exported["segments"][2]["messages"] == [tool]  # type: ignore[index]

    def test_unrecorded_prompt_is_excluded(self) -> None:
        assert TurnRecorder().chain_for(self._rollout()) == "first_prompt_not_recorded"

    def test_episodes_from_rollouts(self) -> None:
        recorder = TurnRecorder()
        first = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        recorder.record(*_turn((1, 2, 3), first, 0, (10, 11)))

        class Tokenizer:
            def decode(self, ids, skip_special_tokens=True):
                del skip_special_tokens
                return "thinking</think>\n\nAnswer " + " ".join(map(str, ids))

        batch = round_examples(_request(), 1)
        rollouts = [self._rollout("trace-0"), self._rollout("trace-1", prompt=(9, 9))]
        episodes, excluded = episodes_from_rollouts(rollouts, batch, recorder, Tokenizer())
        assert [e.episode_id for e in episodes] == ["trace-0"]
        assert episodes[0].final_text == "Answer 12" and episodes[0].prompt_group_id == batch.prompt_group_ids[0]
        assert episodes[0].native_trace is rollouts[0].trace
        actions = [segment for segment in episodes[0].chain.segments if segment.kind == "action"]
        assert [segment.text for segment in actions] == [
            "thinking</think>\n\nAnswer 10 11",
            "thinking</think>\n\nAnswer 12",
        ]
        assert excluded == [{"episode_id": "trace-1", "reason": "first_prompt_not_recorded"}]


class TestRounds:
    def test_round_examples_cycle_the_environment_tasks(self) -> None:
        request = _request()
        first, second = round_examples(request, 1), round_examples(request, 2)
        assert len(first.example_ids) == 4 and first.example_ids[0] == first.example_ids[1]
        assert first.prompt_group_ids == ("round/1/group/0",) * 2 + ("round/1/group/1",) * 2
        assert len(set(first.rollout_ids)) == 4 and first.step == 0 and second.step == 1
        assert set(first.example_ids) | set(second.example_ids) == {f"task/{i}" for i in range(3)}

    def test_latest_complete_checkpoint(self, tmp_path: Path) -> None:
        assert latest_complete_checkpoint(tmp_path) is None
        for round_number, complete in ((1, True), (2, True), (3, False)):
            path = tmp_path / f"checkpoint-{round_number}"
            for name in ("student", "teacher"):
                (path / name).mkdir(parents=True)
                (path / name / "adapter_model.safetensors").write_bytes(b"x")
            for name in ("trainer_state.json", "optimizer.pt", "rng_state.pt")[: 3 if complete else 1]:
                (path / name).write_bytes(b"{}")
        assert latest_complete_checkpoint(tmp_path) == tmp_path / "checkpoint-2"

    def test_interruption_recovery_selects_the_fork_checkpoint(self, tmp_path: Path) -> None:
        output = tmp_path / "trainer"
        checkpoint = output / "checkpoint-1"
        for name in ("student", "teacher"):
            (checkpoint / name).mkdir(parents=True)
            (checkpoint / name / "adapter_model.safetensors").write_bytes(b"x")
        for name in ("trainer_state.json", "optimizer.pt", "rng_state.pt"):
            (checkpoint / name).write_bytes(b"{}")
        request = _prepare_interruption_recovery(_context(tmp_path, Observer()), _request(), output)
        assert isinstance(request.resume_from, LocalArtifactRef)
        assert request.resume_from.path == checkpoint.resolve()


class TestTrlTranslation:
    def test_teacher_views_become_trl_contexts(self) -> None:
        sdpo = pytest.importorskip("trl.experimental.sdpo")
        if not hasattr(sdpo, "MultiTurnSDPOTrainer"):
            pytest.skip("the installed TRL fork predates MultiTurnSDPOTrainer (1.20.0.dev2)")
        views = [
            (_episode("a", 0.0), TeacherView(first_message="F", notes={2: "N"}, last_turn=1)),
            (_episode("b", 1.0), None),
        ]
        selected, excluded = trl_training_episodes(views, "copy")
        assert excluded == [{"episode_id": "b", "reason": "no_teacher_context"}]
        chain, context = selected[0]
        assert chain.episode_id == "a" and chain.turns == 2
        assert context.first_message == "F" and context.notes == {2: "N"} and context.last_turn == 1

    def test_trainer_config_follows_settings(self) -> None:
        sdpo = pytest.importorskip("trl.experimental.sdpo")
        if not hasattr(sdpo, "MultiTurnSDPOConfig"):
            pytest.skip("the installed TRL fork predates MultiTurnSDPOConfig (1.20.0.dev2)")
        config = sdpo_config(
            _request(
                _settings(
                    teacher="start", teacher_update_rate=0.0, loss_tokens="calls", untrained_call_parameters=("body",)
                )
            )
        )
        assert config.teacher_update_rate == 0.0 and config.loss_tokens == "calls"
        assert config.untrained_call_parameters == ("body",)
        assert config.enable_thinking is True and config.learning_rate == 2e-5 and config.episodes_per_step == 4


def _backend(_: RunContext, __: SelfDistillationRequest, output_dir: Path) -> BackendTrainingResult:
    root = output_dir.parent
    adapter = root / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    summary = root / "training-summary.json"
    summary.write_text("{}")
    return BackendTrainingResult(TrainingSummary(2, 0.05, 1.0, 2.0, 2.0), adapter, None, summary)


def test_operation_records_self_distillation_identity(tmp_path: Path) -> None:
    observer = Observer()
    request = _request()
    result = self_distill(_context(tmp_path.resolve(), observer), request, runner=_backend)
    assert result.technique == "self_distill"
    assert result.model.parent == request.policy.id
    started = observer.events[0]
    assert started.name == "training_started"
    assert started.attributes["teacher"] == "ema" and started.attributes["teacher_context"] == "outcome"
    assert started.attributes["self_distill_loss_tokens"] == "all"
    assert any("train/self_distill/final_loss" in batch.values for batch in observer.metrics_seen)
    assert {artifact.role for artifact in observer.artifacts} >= {"model", "summary"}
