"""Soft Dice and Dice + BCE losses, with optional deep supervision."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice(logits, target, eps=1.0):
    """Soft Dice per sample, shape (B,)."""
    p = torch.sigmoid(logits.float())
    target = target.float()
    dims = tuple(range(1, p.ndim))
    return (2 * (p * target).sum(dims) + eps) / (p.sum(dims) + target.sum(dims) + eps)


class SegmentationLoss(nn.Module):
    """alpha * (1 - soft Dice) [+ beta * BCE]. With deep supervision the lower-resolution
    outputs are compared to the max-pooled target and weighted 1, 0.5, 0.25."""

    def __init__(self, kind="dice_bce", alpha=1.0, beta=1.0, eps=1.0, ds_weights=(1.0, 0.5, 0.25)):
        super().__init__()
        if kind not in ("dice", "dice_bce"):
            raise ValueError(f"unknown loss {kind!r}")
        self.kind, self.alpha, self.beta, self.eps = kind, alpha, beta, eps
        self.ds_weights = list(ds_weights)

    @staticmethod
    def from_config(section):
        return SegmentationLoss(section["kind"], section.get("alpha", 1.0), section.get("beta", 1.0),
                                section.get("eps", 1.0))

    def single(self, logits, target):
        loss = self.alpha * (1 - soft_dice(logits, target, self.eps)).mean()
        if self.kind == "dice_bce":
            loss = loss + self.beta * F.binary_cross_entropy_with_logits(logits.float(), target.float())
        return loss

    def forward(self, outputs, target):
        if isinstance(outputs, torch.Tensor):
            return self.single(outputs, target)
        total = 0.0
        for weight, logits in zip(self.ds_weights, outputs):
            t = target if logits.shape[2:] == target.shape[2:] else F.adaptive_max_pool3d(target.float(), logits.shape[2:])
            total = total + weight * self.single(logits, t)
        return total / sum(self.ds_weights[:len(outputs)])
