"""Small, explicit fine-tuning primitives for audited pretrained encoders."""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import Tensor, nn


class FineTuneMode(StrEnum):
    """Preregistered levels of adaptation for the pretrained comparison."""

    LINEAR_PROBE = "linear_probe"
    LORA = "lora"
    PARTIAL_UNFREEZE = "partial_unfreeze"


class LoRALinear(nn.Module):
    """Add a low-rank trainable update to a frozen linear projection."""

    def __init__(self, base: nn.Linear, *, rank: int, alpha: float, dropout: float = 0.0) -> None:
        super().__init__()
        if rank <= 0 or rank > min(base.in_features, base.out_features):
            raise ValueError("rank must fit inside the base projection")
        if alpha <= 0.0 or not 0.0 <= dropout < 1.0:
            raise ValueError("alpha must be positive and dropout must be in [0, 1)")
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=5**0.5)
        self.base.requires_grad_(False)

    def forward(self, inputs: Tensor) -> Tensor:
        dropped: Tensor = self.dropout(inputs)
        update = dropped @ self.lora_a.transpose(0, 1)
        update = update @ self.lora_b.transpose(0, 1)
        base_output: Tensor = self.base(inputs)
        return base_output + update * self.scale


@dataclass(frozen=True, slots=True)
class FineTuneSummary:
    mode: FineTuneMode
    replaced_modules: tuple[str, ...]
    trainable_parameters: int
    total_parameters: int

    @property
    def trainable_fraction(self) -> float:
        return self.trainable_parameters / self.total_parameters


def inject_lora(
    model: nn.Module,
    *,
    target_suffixes: Iterable[str],
    rank: int,
    alpha: float,
    dropout: float = 0.0,
) -> tuple[str, ...]:
    """Replace matching linear layers without depending on a trainer framework."""
    suffixes = tuple(target_suffixes)
    if not suffixes or any(not suffix for suffix in suffixes):
        raise ValueError("at least one non-empty target suffix is required")
    matches: list[tuple[str, nn.Linear]] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name.endswith(suffixes):
            matches.append((name, module))
    if not matches:
        raise ValueError("no linear modules matched the requested LoRA targets")
    for name, module in matches:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(
            parent,
            child_name,
            LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout),
        )
    return tuple(name for name, _ in matches)


def configure_finetuning(
    model: nn.Module,
    *,
    mode: FineTuneMode,
    head_prefixes: Iterable[str],
    lora_target_suffixes: Iterable[str] = (),
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.05,
    unfreeze_prefixes: Iterable[str] = (),
) -> FineTuneSummary:
    """Freeze first, then explicitly authorize only the selected trainable parameters."""
    model.requires_grad_(False)
    replaced: tuple[str, ...] = ()
    if mode is FineTuneMode.LORA:
        replaced = inject_lora(
            model,
            target_suffixes=lora_target_suffixes,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
        )
    authorized = tuple(head_prefixes)
    if mode is FineTuneMode.PARTIAL_UNFREEZE:
        unfreeze = tuple(unfreeze_prefixes)
        authorized += unfreeze
        if not unfreeze:
            raise ValueError("partial unfreezing requires an explicit module prefix")
    for name, parameter in model.named_parameters():
        if name.startswith(authorized) or ".lora_a" in name or ".lora_b" in name:
            parameter.requires_grad_(True)
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    if trainable == 0:
        raise ValueError("fine-tuning policy selected no trainable parameters")
    return FineTuneSummary(
        mode=mode,
        replaced_modules=replaced,
        trainable_parameters=trainable,
        total_parameters=total,
    )


def trainable_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """Return only learned deltas/heads so the base checkpoint is never republished."""
    return {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
