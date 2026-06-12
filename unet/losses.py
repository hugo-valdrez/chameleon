"""
 Loss functions for U-Net.

 For binary segmentation with class imbalance (skin vs. background), pure BCE
 tends to under-weight the foreground class. Combining it with a Dice term
 directly optimizes the overlap metric we care about, and typically gives a
 noticeable bump in Dice/IoU at no architectural cost.
"""

import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """Soft Dice loss on raw logits.

    Dice = 2 * |A ∩ B| / (|A| + |B|).
    Computed on sigmoid(logits) so the operation stays differentiable
    (the threshold used in metrics is non-differentiable).
    """
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits, target):
        probs = torch.sigmoid(logits)
        intersection = (probs * target).sum()
        denom = probs.sum() + target.sum() + self.eps
        return 1.0 - (2.0 * intersection) / denom


class BCEDiceLoss(nn.Module):
    """Weighted sum of BCEWithLogitsLoss and DiceLoss.

    bce_weight=1.0, dice_weight=1.0 is a common default and a good starting point.
    """
    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        return self.bce_weight * self.bce(logits, target) + self.dice_weight * self.dice(logits, target)
