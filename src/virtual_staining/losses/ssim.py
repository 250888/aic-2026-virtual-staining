"""Self-contained differentiable SSIM and adaptive small-image MS-SSIM.

==== 中文修复说明（2026-10-29 · 仅改本文件；评测侧 metrics/image_metrics.py 是金标准，绝不动）====

【修复内容 1 · 裁边界（错配 A：训练与评测的边界处理相反）】
  旧实现用 F.conv2d(..., padding=window // 2) 的 zero-padding 算局部统计量，随后对
  **整张** ssim_map 取均值——四边宽度 (window-1)//2 的边界环被零填充污染；256x256、
  window=11、pad=5 时该环占 1-(246/256)^2 = 7.65% 像素，7.65% 的梯度花在评委不打分的位置。
  评测侧（metrics/image_metrics.py:calculate_ssim）调用 skimage.metrics.structural_similarity
  （win_size 由 _ssim_window 决定，256x256 默认 7），skimage 算完整张 ssim_map 后
  先把 (win_size-1)//2 的边界环 crop 掉再取均值。故本实现对 ssim_map 按
  margin=(window-1)//2 裁掉四边后再取均值：margin 与 conv 的 padding 同宽，裁后每个
  位置的邻域完全落在原图内，zero-padding 的影响被彻底移除，与评测"先裁后均值"口径一致。

【修复内容 2 · 双窗口（错配 B：训练与评测的窗口不一致）】
  训练旧口径是 11x11 Gaussian(sigma=1.5)；评测默认是 7x7 uniform
  （image_metrics._ssim_window: min(7, spatial_min) -> 7；skimage 默认 gaussian_weights=False
  即 uniform 窗）。故默认 dual_window=True：同时计算 7x7 uniform 与
  window_size(默认 11)x11 Gaussian(sigma=1.5) 两路 SSIM，各占 0.5 权重求和后返回——
  评委用哪个窗口打分，训练都有一半梯度朝它优化。

【向后兼容与数值安全】
  SSIMLoss / DifferentiableSSIM 的构造签名只增不改：原有 (data_range, window_size)
  保持原位且默认不变（data_range=1.0），现有配方的传参方式不会报错；新增的
  sigma=1.5、crop_border=True、dual_window=True 均为带默认值的关键字参数，A/B 对照
  可用 SSIMLoss(crop_border=False, dual_window=False) 退回旧口径。分母常量仍为
  C1=(0.01*data_range)**2、C2=(0.03*data_range)**2；均在 float32 上下文内计算；取均值前
  对 ssim_map 做 nan_to_num 防护（原文件无 NaN 防护，此处新增），单点 NaN/Inf 不再
  污染整批均值。

【不改的部分】
  differentiable_ms_ssim / MSSSIMLoss 的数值路径保持原样（仅 SSIM 通路对齐评测；
  ms-ssim 仅额外获得 NaN 防护），metrics/image_metrics.py 一字不动。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .charbonnier import float32_context

# 双窗口 SSIM 的两路配置：7x7 uniform（评测 image_metrics._ssim_window 的默认口径）
# 与 window_size x window_size Gaussian（默认 11x11, sigma=1.5，训练历史口径）。
# 权重各 0.5：评委只用其中一个窗口打分时，训练仍有一半梯度指向它。
_DUAL_UNIFORM_WINDOW = 7
_DUAL_UNIFORM_WEIGHT = 0.5
_DUAL_GAUSSIAN_WEIGHT = 0.5


def _effective_window(requested: int, height: int, width: int) -> int:
    size = min(requested, height, width)
    if size % 2 == 0:
        size -= 1
    return max(size, 1)


def _gaussian_kernel(window_size: int, sigma: float, channels: int, reference: Tensor) -> Tensor:
    if window_size == 1:
        one_dimensional = reference.new_ones(1)
    else:
        coordinates = torch.arange(window_size, device=reference.device, dtype=torch.float32)
        coordinates = coordinates - (window_size - 1) / 2
        effective_sigma = min(sigma, max(window_size / 3.0, 0.5))
        one_dimensional = torch.exp(-(coordinates.square()) / (2.0 * effective_sigma**2))
        one_dimensional = one_dimensional / one_dimensional.sum()
    kernel = torch.outer(one_dimensional, one_dimensional)
    return kernel.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


def _uniform_kernel(window_size: int, channels: int, reference: Tensor) -> Tensor:
    """Mean filter matching skimage's default non-Gaussian SSIM window."""
    weight = 1.0 / (window_size * window_size)
    kernel = reference.new_full((window_size, window_size), weight)
    return kernel.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


def _ssim_components(
    prediction: Tensor,
    target: Tensor,
    *,
    data_range: float,
    window_size: int,
    sigma: float,
    k1: float,
    k2: float,
    uniform_window: bool = False,
    crop_border: bool = False,
) -> tuple[Tensor, Tensor]:
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError(
            "SSIM expects equal BCHW tensors, got "
            f"{tuple(prediction.shape)} and {tuple(target.shape)}"
        )
    channels = prediction.shape[1]
    window = _effective_window(window_size, prediction.shape[-2], prediction.shape[-1])
    if uniform_window:
        kernel = _uniform_kernel(window, channels, prediction)
    else:
        kernel = _gaussian_kernel(window, sigma, channels, prediction)
    padding = window // 2
    mu_prediction = F.conv2d(prediction, kernel, padding=padding, groups=channels)
    mu_target = F.conv2d(target, kernel, padding=padding, groups=channels)
    mu_prediction_squared = mu_prediction.square()
    mu_target_squared = mu_target.square()
    mu_product = mu_prediction * mu_target

    variance_prediction = (
        F.conv2d(prediction.square(), kernel, padding=padding, groups=channels)
        - mu_prediction_squared
    ).clamp_min(0.0)
    variance_target = (
        F.conv2d(target.square(), kernel, padding=padding, groups=channels)
        - mu_target_squared
    ).clamp_min(0.0)
    covariance = (
        F.conv2d(prediction * target, kernel, padding=padding, groups=channels) - mu_product
    )

    constant1 = (k1 * data_range) ** 2
    constant2 = (k2 * data_range) ** 2
    luminance = (2.0 * mu_product + constant1) / (
        mu_prediction_squared + mu_target_squared + constant1
    )
    contrast_structure = (2.0 * covariance + constant2) / (
        variance_prediction + variance_target + constant2
    )
    ssim_map = luminance * contrast_structure

    # 裁掉 zero-padding 污染的边界环，与 skimage"先裁后均值"口径一致：
    # margin 即 conv 的 padding 宽度；window <= min(H, W) 保证裁后每维至少剩 1 行/列。
    if crop_border:
        margin = (window - 1) // 2
        if margin > 0:
            ssim_map = ssim_map[..., margin:-margin, margin:-margin]
            contrast_structure = contrast_structure[..., margin:-margin, margin:-margin]

    # 取均值前的数值防护：NaN/Inf 位置归零，不再污染整批均值（原文件无此防护，新增）。
    ssim_map = torch.nan_to_num(ssim_map, nan=0.0, posinf=1.0, neginf=-1.0)
    contrast_structure = torch.nan_to_num(contrast_structure, nan=0.0, posinf=1.0, neginf=-1.0)
    dimensions = (1, 2, 3)
    return ssim_map.mean(dim=dimensions), contrast_structure.mean(dim=dimensions)


def differentiable_ssim(
    prediction: Tensor,
    target: Tensor,
    *,
    data_range: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
    size_average: bool = True,
    crop_border: bool = True,
    dual_window: bool = True,
) -> Tensor:
    """Compute differentiable SSIM in float32, including under outer AMP.

    ``crop_border=True`` 先裁掉 ``(window-1)//2`` 边界环再取均值（对齐 skimage）；
    ``dual_window=True`` 返回 7x7 uniform 与 window_size Gaussian 两路各 0.5 的加权和。
    两者同时置 False 时退回旧口径（zero-pad 全图均值、单高斯窗口），供 A/B 对照。
    """

    if data_range <= 0.0 or window_size < 1 or sigma <= 0.0:
        raise ValueError("data_range, window_size, and sigma must be positive")
    with float32_context(prediction):
        prediction_float = prediction.float()
        target_float = target.float()
        if dual_window:
            uniform_scores, _ = _ssim_components(
                prediction_float,
                target_float,
                data_range=data_range,
                window_size=_DUAL_UNIFORM_WINDOW,
                sigma=sigma,
                k1=k1,
                k2=k2,
                uniform_window=True,
                crop_border=crop_border,
            )
            gaussian_scores, _ = _ssim_components(
                prediction_float,
                target_float,
                data_range=data_range,
                window_size=window_size,
                sigma=sigma,
                k1=k1,
                k2=k2,
                crop_border=crop_border,
            )
            scores = (
                _DUAL_UNIFORM_WEIGHT * uniform_scores
                + _DUAL_GAUSSIAN_WEIGHT * gaussian_scores
            )
        else:
            scores, _ = _ssim_components(
                prediction_float,
                target_float,
                data_range=data_range,
                window_size=window_size,
                sigma=sigma,
                k1=k1,
                k2=k2,
                crop_border=crop_border,
            )
        scores = scores.clamp(min=-1.0, max=1.0)
        return scores.mean() if size_average else scores


def differentiable_ms_ssim(
    prediction: Tensor,
    target: Tensor,
    *,
    data_range: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
    weights: Sequence[float] = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333),
    size_average: bool = True,
) -> Tensor:
    """Compute MS-SSIM while automatically reducing levels for tiny tensors."""

    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("MS-SSIM expects equal BCHW tensors")
    if not weights or any(weight <= 0.0 for weight in weights):
        raise ValueError("MS-SSIM weights must be a non-empty positive sequence")
    minimum_size = min(prediction.shape[-2:])
    available_levels = max(1, int(math.floor(math.log2(max(minimum_size, 1)))) + 1)
    level_count = min(len(weights), available_levels)
    level_weights = prediction.new_tensor(tuple(weights[:level_count]), dtype=torch.float32)
    level_weights = level_weights / level_weights.sum()

    with float32_context(prediction):
        current_prediction = prediction.float()
        current_target = target.float()
        ssim_values: list[Tensor] = []
        contrast_values: list[Tensor] = []
        for level in range(level_count):
            score, contrast = _ssim_components(
                current_prediction,
                current_target,
                data_range=data_range,
                window_size=window_size,
                sigma=sigma,
                k1=0.01,
                k2=0.03,
            )
            ssim_values.append(score.clamp_min(1e-6))
            contrast_values.append(contrast.clamp_min(1e-6))
            if level + 1 < level_count:
                current_prediction = F.avg_pool2d(current_prediction, kernel_size=2, stride=2)
                current_target = F.avg_pool2d(current_target, kernel_size=2, stride=2)

        result = ssim_values[-1].pow(level_weights[-1])
        for level, contrast in enumerate(contrast_values[:-1]):
            result = result * contrast.pow(level_weights[level])
        result = result.clamp(min=0.0, max=1.0)
        return result.mean() if size_average else result


class DifferentiableSSIM(nn.Module):
    """Module wrapper around :func:`differentiable_ssim`."""

    def __init__(
        self,
        data_range: float = 1.0,
        window_size: int = 11,
        *,
        sigma: float = 1.5,
        crop_border: bool = True,
        dual_window: bool = True,
    ) -> None:
        super().__init__()
        self.data_range = data_range
        self.window_size = window_size
        self.sigma = sigma
        self.crop_border = crop_border
        self.dual_window = dual_window

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        return differentiable_ssim(
            prediction,
            target,
            data_range=self.data_range,
            window_size=self.window_size,
            sigma=self.sigma,
            crop_border=self.crop_border,
            dual_window=self.dual_window,
        )


class SSIMLoss(DifferentiableSSIM):
    """``1 - SSIM`` reconstruction loss (aligned with the evaluation SSIM by default)."""

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        return 1.0 - super().forward(prediction, target)


class MultiScaleSSIM(nn.Module):
    """Module wrapper for adaptive MS-SSIM."""

    def __init__(
        self,
        data_range: float = 1.0,
        window_size: int = 11,
        weights: Sequence[float] = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333),
    ) -> None:
        super().__init__()
        self.data_range = data_range
        self.window_size = window_size
        self.weights = tuple(float(weight) for weight in weights)

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        return differentiable_ms_ssim(
            prediction,
            target,
            data_range=self.data_range,
            window_size=self.window_size,
            weights=self.weights,
        )


class MSSSIMLoss(MultiScaleSSIM):
    """``1 - MS-SSIM`` reconstruction loss."""

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        return 1.0 - super().forward(prediction, target)
