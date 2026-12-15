"""Start adapters must load completely (docs/plan/agentic-rl-parity.md).

A Qwen3.5 adapter trained on the vision-language class names its layers
``model.language_model.layers.*``; the text-only causal-LM class names them ``model.layers.*``.
PEFT only warned and left a fresh LoRA, so two GRPO runs silently trained the base model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
from posttrain.train.backends.trl.common import load_peft_adapter  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402


class _Layer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(4, 4, bias=False)


class _Inner(torch.nn.Module):
    def __init__(self, vision_language: bool) -> None:
        super().__init__()
        layers = torch.nn.ModuleList([_Layer(), _Layer()])
        if vision_language:
            self.language_model = torch.nn.Module()
            self.language_model.layers = layers
        else:
            self.layers = layers


class _Toy(torch.nn.Module):
    def __init__(self, vision_language: bool) -> None:
        super().__init__()
        self.model = _Inner(vision_language)


def _save_adapter(path: Path, *, vision_language: bool) -> dict:
    torch.manual_seed(0)
    model = peft.get_peft_model(
        _Toy(vision_language), peft.LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj"], init_lora_weights=False)
    )
    model.save_pretrained(path)
    return load_file(str(path / "adapter_model.safetensors"))


def _variant(path: Path) -> Any:
    from types import SimpleNamespace

    from posttrain.common import LocalArtifactRef

    return cast(Any, SimpleNamespace(artifact=LocalArtifactRef(path, "0" * 64)))


def _imports():
    return {"PeftModel": peft.PeftModel}


def test_vision_language_adapter_loads_into_the_text_model(tmp_path: Path) -> None:
    saved = _save_adapter(tmp_path, vision_language=True)
    assert any(".language_model." in key for key in saved)
    loaded = load_peft_adapter(_Toy(vision_language=False), _variant(tmp_path), _imports(), trainable=True)
    state = {k.replace(".default.", "."): v for k, v in loaded.state_dict().items()}
    for key, value in saved.items():
        assert torch.allclose(state[key.replace(".language_model.", ".", 1)], value)


def test_text_adapter_loads_into_the_vision_language_model(tmp_path: Path) -> None:
    saved = _save_adapter(tmp_path, vision_language=False)
    loaded = load_peft_adapter(_Toy(vision_language=True), _variant(tmp_path), _imports(), trainable=True)
    state = {k.replace(".default.", "."): v for k, v in loaded.state_dict().items()}
    for key, value in saved.items():
        assert torch.allclose(state[key.replace(".model.layers.", ".model.language_model.layers.", 1)], value)


def test_an_adapter_that_matches_nothing_is_refused(tmp_path: Path) -> None:
    saved = _save_adapter(tmp_path, vision_language=False)
    save_file(
        {key.replace("q_proj", "k_proj"): value for key, value in saved.items()},
        str(tmp_path / "adapter_model.safetensors"),
    )
    with pytest.raises(ValueError, match="match no module"):
        load_peft_adapter(_Toy(vision_language=False), _variant(tmp_path), _imports(), trainable=True)
