"""VGG-19 Perceptual Loss for grayscale image restoration."""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class VGG19Features(nn.Module):
    """Extract multi-scale features from pretrained VGG-19.

    Uses layers relu1_2, relu2_2, relu3_4, relu4_4 for feature extraction.
    Input is grayscale (1 channel) → replicated to 3 channels for VGG.
    """

    # VGG-19 layer indices for relu1_2, relu2_2, relu3_4, relu4_4
    _LAYER_INDICES = (3, 8, 17, 26)

    def __init__(self) -> None:
        super().__init__()
        try:
            from torchvision.models import VGG19_Weights, vgg19
            vgg = vgg19(weights=VGG19_Weights.DEFAULT)
        except ImportError:
            from torchvision.models import vgg19
            vgg = vgg19(pretrained=True)

        features = vgg.features
        self.slices = nn.ModuleList()
        prev = 0
        for idx in self._LAYER_INDICES:
            self.slices.append(nn.Sequential(*list(features[prev:idx + 1])))
            prev = idx + 1

        # Freeze all parameters
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x: Tensor) -> list[Tensor]:
        # x: (B, 1, H, W) → replicate to (B, 3, H, W)
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        features = []
        for slice_module in self.slices:
            x = slice_module(x)
            features.append(x)
        return features


class PerceptualLoss(nn.Module):
    """Perceptual loss using VGG-19 features.

    Computes L1 distance between feature maps at multiple scales.
    Features are normalized per-layer for stability.
    """

    def __init__(self, feature_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0)) -> None:
        super().__init__()
        self.vgg = VGG19Features()
        self.feature_weights = feature_weights

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        pred_features = self.vgg(prediction)
        target_features = self.vgg(target)

        loss = prediction.sum() * 0.0  # zero tensor on correct device
        for pred_feat, target_feat, weight in zip(
            pred_features, target_features, self.feature_weights, strict=False
        ):
            if weight > 0:
                loss = loss + weight * F.l1_loss(pred_feat, target_feat)
        return loss
