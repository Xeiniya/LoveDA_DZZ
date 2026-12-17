"""Функции потерь: CE, взвешенная CE, Combo = α·wCE + (1−α)·Dice."""
from __future__ import annotations

import torch
import torch.nn as nn

from utils import IGNORE_INDEX


class ComboLoss(nn.Module):
    """L = α·L_CE(w) + (1 − α)·L_Dice.

    Замечание к формуле (2.10): nn.CrossEntropyLoss(weight=w, reduction="mean") делит
    сумму не на N, а на Σ_i w_{y_i} (взвешенное среднее по размеченным пикселям).
    Dice из SMP считается по всем пикселям мини-батча, классы, отсутствующие в батче,
    обнуляются.
    """

    def __init__(self, alpha: float = 0.5, class_weights: torch.Tensor | None = None, ignore_index: int = IGNORE_INDEX):
        super().__init__()
        import segmentation_models_pytorch as smp

        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha должен лежать в [0, 1]")
        self.alpha = alpha
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice = smp.losses.DiceLoss(mode="multiclass", from_logits=True, ignore_index=ignore_index)

    def forward(self, logits, target):
        return self.alpha * self.ce(logits, target) + (1.0 - self.alpha) * self.dice(logits, target)


def build_loss(name: str, class_weights: torch.Tensor | None = None, alpha: float = 0.5):
    if name == "ce":
        return nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    if name == "wce":
        return nn.CrossEntropyLoss(weight=class_weights, ignore_index=IGNORE_INDEX)
    if name == "combo":
        return ComboLoss(alpha=alpha, class_weights=class_weights)
    raise ValueError(f"неизвестная функция потерь: {name}")
