"""Catalog-to-capability wiring that requires no project Python modules."""

from pathlib import Path

import pytest
from posttrain.catalog import open_catalog
from posttrain.common import CatalogRef, ExecutionTarget, HostedInferenceBinding, ModelVariant
from posttrain.data import DatasetLoadPlan, SupervisedDataset, resolve_dataset_source
from posttrain.train import SFTRequest, SFTSettings, TrainingBinding


def test_global_dataset_builds_public_sft_request_without_project_code(tmp_path: Path) -> None:
    catalog = open_catalog(scope="empty-project")

    dataset_plan = catalog.resolve(CatalogRef("dataset", "datasets/posttrain-sft-smoke@1")).value
    model = catalog.resolve(CatalogRef("model", "models/qwen3.5-2b@bf16")).value
    settings = catalog.resolve(CatalogRef("training", "qwen3.5-2b/sft-smoke-v2")).value
    training = catalog.resolve(CatalogRef("training", "training/qwen3.5-trl-lora@1")).value

    assert isinstance(dataset_plan, DatasetLoadPlan)
    assert isinstance(model, ModelVariant)
    assert isinstance(settings, SFTSettings)
    assert isinstance(training, TrainingBinding)
    dataset = resolve_dataset_source(
        dataset_plan,
        state_dir=tmp_path / ".posttrain" / "state",
        project_root=tmp_path,
    )
    assert isinstance(dataset, SupervisedDataset)

    request = SFTRequest(model=model, data=dataset, settings=settings, training=training)
    assert request.data.descriptor.id == "datasets/posttrain-sft-smoke"
    assert request.data.descriptor.num_examples == 2


@pytest.mark.parametrize(
    ("target_id", "memory_gb", "accelerator_model", "architecture"),
    [
        ("targets/rtx-pro-4500-32gb", 32, "RTXPRO4500", "blackwell"),
        ("targets/rtx-pro-6000-96gb", 96, "RTXPRO6000", "blackwell"),
        ("targets/h100-80gb", 80, "H100", "hopper"),
        ("targets/h200-141gb", 141, "H200", "hopper"),
        ("targets/nebius-h200-141gb-spot", 141, "H200", "hopper"),
        ("targets/nebius-rtx-pro-6000-96gb-spot", 96, "RTXPRO6000", "blackwell"),
    ],
)
def test_framework_catalog_exposes_versioned_hardware_profile_facts(
    target_id: str,
    memory_gb: int,
    accelerator_model: str,
    architecture: str,
) -> None:
    catalog = open_catalog(scope="empty-project")

    target = catalog.resolve(CatalogRef("target", target_id)).value

    assert isinstance(target, ExecutionTarget)
    assert target.memory_gb == memory_gb
    assert target.hardware is not None
    assert target.hardware.accelerator_model == accelerator_model
    assert target.hardware.gpu_architecture == architecture
    assert target.hardware.supports_bf16 is True
    assert target.hardware.supports_mtp is True
    assert target.hardware.supports_turboquant is True
    if target_id.startswith("targets/nebius-"):
        assert target.placement["backends"] == ["nebius"]
        assert target.placement["gpu_names"] == [accelerator_model]
        assert target.placement["spot_policy"] == "spot"
        assert target.placement["max_price"] == 2
        assert target.placement["gpu_count"] == target.placement["world_size"] == 1
        assert target.placement["disk_gb"] == 160


def test_framework_catalog_exposes_openrouter_deepseek_judge_without_model_artifact() -> None:
    catalog = open_catalog(scope="empty-project")

    binding = catalog.resolve(
        CatalogRef("hosted-inference", "hosted-inference/deepseek-v4-flash-openrouter-judge@1")
    ).value

    assert isinstance(binding, HostedInferenceBinding)
    assert binding.model.model == "deepseek/deepseek-v4-flash-0731"
    assert binding.provider == "open-inference/fp8"
    assert binding.provider_profile.structured_output == "json-schema"
    assert binding.model.capabilities == {"system-role": True, "reasoning": True}
    assert binding.max_cost_usd_micros == 4_990_000
    assert binding.service.origin == "https://openrouter.ai"
    assert binding.service.provider_policy["allow_fallbacks"] is False
    assert binding.service.provider_policy["zdr"] is False
    assert not hasattr(binding.model, "artifact")
