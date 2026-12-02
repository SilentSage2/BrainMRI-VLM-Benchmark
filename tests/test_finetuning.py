import pytest
import torch
from torch import nn

from mri_vlm.finetuning import (
    FineTuneMode,
    LoRALinear,
    configure_finetuning,
    trainable_state_dict,
)


class TinyAuditedEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.ModuleDict(
            {
                "query": nn.Linear(8, 8),
                "value": nn.Linear(8, 8),
            }
        )
        self.answer_head = nn.Linear(8, 3)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder["query"](inputs) + self.encoder["value"](inputs)
        output: torch.Tensor = self.answer_head(hidden)
        return output


def test_linear_probe_freezes_encoder() -> None:
    model = TinyAuditedEncoder()
    summary = configure_finetuning(
        model, mode=FineTuneMode.LINEAR_PROBE, head_prefixes=("answer_head",)
    )
    assert summary.trainable_fraction < 0.25
    assert all(not parameter.requires_grad for parameter in model.encoder.parameters())
    assert all(parameter.requires_grad for parameter in model.answer_head.parameters())


def test_lora_updates_only_low_rank_deltas_and_head() -> None:
    torch.manual_seed(4)
    model = TinyAuditedEncoder()
    summary = configure_finetuning(
        model,
        mode=FineTuneMode.LORA,
        head_prefixes=("answer_head",),
        lora_target_suffixes=("query", "value"),
        lora_rank=2,
        lora_alpha=4.0,
        lora_dropout=0.0,
    )
    assert summary.replaced_modules == ("encoder.query", "encoder.value")
    assert isinstance(model.encoder["query"], LoRALinear)
    loss = model(torch.randn(4, 8)).square().mean()
    loss.backward()
    state = trainable_state_dict(model)
    assert set(state) == {
        "encoder.query.lora_a",
        "encoder.query.lora_b",
        "encoder.value.lora_a",
        "encoder.value.lora_b",
        "answer_head.weight",
        "answer_head.bias",
    }
    assert model.encoder["query"].base.weight.grad is None
    assert model.encoder["query"].lora_b.grad is not None


def test_lora_requires_a_matching_projection() -> None:
    with pytest.raises(ValueError, match="no linear modules"):
        configure_finetuning(
            TinyAuditedEncoder(),
            mode=FineTuneMode.LORA,
            head_prefixes=("answer_head",),
            lora_target_suffixes=("missing",),
        )
