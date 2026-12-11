"""Multi-scale, multi-task restoration objective with organ reweighting, wavelet supervision, expectile shift and histogram-balanced MSE.

本文件是 composite_wavelet.py 的后继版本：在完整保留 organ 逐样本重加权、
Haar 小波分层监督与评测对齐 SSIM 的前提下，新增两个可选损失项，目标是把估
计点从"条件中位数"推向"条件均值/更高分位"（诊断实验定位：L1/Charbonnier
类点损失在多图一对多歧义区收敛到条件中位数，低频频率增益 G_low 被压到约
0.33，而架构单图可拟合到 G_low≈1.0，故属损失的统计目标问题而非容量问题）：

* Expectile（非对称 L2 / NNLS）—— ``expectile_tau > 0.5`` 时对"预测偏低"
  （d = pred - target <= 0）按 tau 罚、"预测偏高"按 1-tau 罚，整体把预测
  往上推；``expectile_tau == 0.5`` 时系数恒为 0.5，0.5*d^2 与 d^2 逐位相同
  （2 的负幂缩放无舍入），与纯 MSE 逐位一致（验证脚本已证明）。
* Balanced MSE（CVPR 2022, arXiv:2203.16427 的直方图重加权实现）—— 用目标
  边缘分布 p(y) 的倒数对逐像素平方误差重加权，稀少的高 y 值被放大；未提供
  ``target_histogram`` 时该项退化为纯 MSE 并在 ``LossOutput.details`` 里标注
  ``balanced_mse_inactive_reason``，不静默出错。

默认（两个 weight 都为 0）时与 composite_wavelet.py 逐位相同。两项均只作用
于主尺度（与 prediction 同分辨率），不碰 deep supervision；organ 开启时与
小波项一样进入逐样本加权（乘在该样本全部损失项之和上，分母恒为批大小）。
不引入任何第三方依赖，不改变 LossWeights 结构（config 序列化格式不变）。
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from virtual_staining.models.registry import RestorationOutput

from .charbonnier import CharbonnierLoss, float32_context, structure_weight_map
from .frequency import FrequencyAmplitudeLoss
from .gradient import GradientLoss
from .prototype import PrototypeRegularization
from .ssim import MSSSIMLoss, SSIMLoss

# Balanced MSE 的密度下限：直方图空箱（p̂=0）时权重封顶在 1/eps，避免除零炸裂
_BALANCED_MSE_DENSITY_EPS = 1e-6


def _normalize_task_name(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalnum())


def _zero_from_predictions(predictions: Mapping[str, Tensor]) -> Tensor:
    if not predictions:
        raise ValueError("At least one prediction is required")
    return next(iter(predictions.values())).sum() * 0.0


def _haar_decompose_once(
    x: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """One-level orthogonal Haar split into an LL approximation and LH/HL/HH details.

    Uses a 2x2 average for LL and hand-written differences for the detail bands, so no
    third-party wavelet dependency is required.  The normalization preserves energy
    (the summed squared band coefficients equal the summed squared input coefficients).
    Odd-sized inputs are cropped by at most one row/column per level.
    """

    height, width = x.shape[-2:]
    even_height = height - (height % 2)
    even_width = width - (width % 2)
    x = x[..., :even_height, :even_width]
    ll = 2.0 * F.avg_pool2d(x, kernel_size=2, stride=2)
    top_left = x[..., 0::2, 0::2]
    top_right = x[..., 0::2, 1::2]
    bottom_left = x[..., 1::2, 0::2]
    bottom_right = x[..., 1::2, 1::2]
    lh = (top_left + top_right - bottom_left - bottom_right) * 0.5
    hl = (top_left - top_right + bottom_left - bottom_right) * 0.5
    hh = (top_left - top_right - bottom_left + bottom_right) * 0.5
    return ll, lh, hl, hh


def _haar_decompose(x: Tensor, levels: int) -> tuple[Tensor, list[Tensor]]:
    """Iterate the Haar split; returns the deepest LL plus every detail band in order."""

    details: list[Tensor] = []
    ll = x
    for _ in range(levels):
        ll, lh, hl, hh = _haar_decompose_once(ll)
        details.extend((lh, hl, hh))
    return ll, details


def task_correlation_loss(
    predictions: Mapping[str, Tensor],
    targets: Mapping[str, Tensor],
    *,
    pool_size: int = 16,
) -> Tensor:
    """Match per-sample inter-marker spatial correlation matrices."""

    common_tasks = [task for task in predictions if task in targets]
    if len(common_tasks) < 2:
        return _zero_from_predictions(predictions)
    if pool_size < 1:
        raise ValueError("Correlation pool size must be positive")

    prediction_vectors: list[Tensor] = []
    target_vectors: list[Tensor] = []
    reference = predictions[common_tasks[0]]
    with float32_context(reference):
        for task in common_tasks:
            prediction = predictions[task].float().mean(dim=1, keepdim=True)
            target = targets[task].float().mean(dim=1, keepdim=True)
            if target.shape[-2:] != prediction.shape[-2:]:
                target = F.interpolate(target, size=prediction.shape[-2:], mode="area")
            pooled_size = (
                min(pool_size, prediction.shape[-2]),
                min(pool_size, prediction.shape[-1]),
            )
            prediction = F.adaptive_avg_pool2d(prediction, pooled_size).flatten(1)
            target = F.adaptive_avg_pool2d(target, pooled_size).flatten(1)
            prediction_vectors.append(prediction)
            target_vectors.append(target)

        prediction_matrix = torch.stack(prediction_vectors, dim=1)
        target_matrix = torch.stack(target_vectors, dim=1)
        prediction_matrix = prediction_matrix - prediction_matrix.mean(dim=-1, keepdim=True)
        target_matrix = target_matrix - target_matrix.mean(dim=-1, keepdim=True)
        prediction_matrix = F.normalize(prediction_matrix, dim=-1, eps=1e-6)
        target_matrix = F.normalize(target_matrix, dim=-1, eps=1e-6)
        prediction_correlation = torch.matmul(
            prediction_matrix,
            prediction_matrix.transpose(1, 2),
        )
        target_correlation = torch.matmul(target_matrix, target_matrix.transpose(1, 2))
        return (prediction_correlation - target_correlation).abs().mean()


@dataclass(slots=True)
class LossWeights:
    """Weights for reconstruction and auxiliary objective terms."""

    charbonnier: float = 0.40
    ssim: float = 0.35
    ms_ssim: float = 0.10
    gradient: float = 0.10
    frequency: float = 0.05
    correlation: float = 0.02
    prototype_activation: float = 0.001
    prototype_diversity: float = 0.001

    def validate(self) -> None:
        values = asdict(self)
        negative = [name for name, value in values.items() if value < 0.0]
        if negative:
            raise ValueError(f"Loss weights cannot be negative: {', '.join(negative)}")
        reconstruction_sum = sum(
            values[name] for name in ("charbonnier", "ssim", "ms_ssim", "gradient", "frequency")
        )
        if reconstruction_sum <= 0.0:
            raise ValueError("At least one reconstruction loss must have positive weight")


@dataclass(slots=True)
class LossOutput:
    """Composite scalar together with graph-connected diagnostic components."""

    total: Tensor
    components: dict[str, Tensor]
    per_task: dict[str, Tensor]
    # 轻量诊断通道（字符串键值，不进计算图）：如 Balanced MSE 的退化原因标注
    details: dict[str, Any] = field(default_factory=dict)

    def __iter__(self) -> Iterator[Any]:
        yield self.total
        yield self.components

    def item(self) -> float:
        return self.total.item()


def _extract_predictions(
    output: RestorationOutput | Mapping[str, Any] | Tensor,
) -> tuple[
    dict[str, Tensor],
    dict[str, dict[int, Tensor]],
    Mapping[str, Tensor],
    Mapping[str, Tensor],
]:
    if isinstance(output, Tensor):
        return {"target": output}, {}, {}, {}
    if isinstance(output, RestorationOutput):
        return (
            output.predictions,
            output.deep_supervision,
            output.prototype_features,
            output.prototype_banks,
        )
    if not isinstance(output, Mapping):
        raise TypeError(f"Unsupported loss output type: {type(output).__name__}")
    if "predictions" in output:
        predictions_value = output["predictions"]
        if not isinstance(predictions_value, Mapping):
            raise TypeError("The 'predictions' field must be a mapping")
        predictions = {str(name): value for name, value in predictions_value.items()}
        deep = output.get("deep_supervision", {})
        features = output.get("prototype_features", {})
        banks = output.get("prototype_banks", {})
        return predictions, dict(deep), features, banks
    predictions = {str(name): value for name, value in output.items() if isinstance(value, Tensor)}
    return predictions, {}, {}, {}


def _align_targets(
    targets: Mapping[str, Tensor] | Tensor,
    prediction_tasks: Sequence[str],
) -> dict[str, Tensor]:
    if isinstance(targets, Tensor):
        if len(prediction_tasks) != 1:
            raise ValueError("A tensor target is only valid for a single prediction task")
        return {prediction_tasks[0]: targets}
    if len(prediction_tasks) == 1 and len(targets) == 1:
        return {prediction_tasks[0]: next(iter(targets.values()))}
    normalized_targets = {_normalize_task_name(str(name)): value for name, value in targets.items()}
    aligned: dict[str, Tensor] = {}
    for task in prediction_tasks:
        normalized = _normalize_task_name(task)
        if normalized not in normalized_targets:
            available = ", ".join(str(name) for name in targets)
            raise KeyError(f"Missing target for {task!r}; available: {available}")
        aligned[task] = normalized_targets[normalized]
    return aligned


class CompositeRestorationLoss(nn.Module):
    """Competition-aligned objective for one or more marker predictions.

    When ``organ_weight_enabled`` is set and :meth:`forward` receives
    per-sample ``organ`` labels, every sample's loss — all reconstruction
    terms across all deep-supervision scales, plus the wavelet term when it
    is active, plus the expectile / balanced-MSE terms when they are active,
    plus the correlation term — is multiplied by its organ's score weight
    before averaging, so optimization attention follows the evaluation
    weights instead of the raw data proportions.  Weights are alpha-powered
    and normalized to in-batch mean 1, keeping the weight sum equal to the
    batch size so the effective learning rate does not drift.  The prototype
    regularizer aggregates prototype usage across the batch and therefore
    stays unweighted.  Organ labels are consumed exclusively inside this loss
    and must never reach model inputs (competition compliance rule R06).
    With the feature disabled (default) or without an ``organ`` argument,
    the computation is bit-identical to the original objective.

    When ``wavelet_enabled`` is set together with a positive
    ``wavelet_weight``, an additional Haar wavelet decomposition
    supervision term is computed at the main (prediction) resolution only:
    the deepest LL subband is driven by L1 weighted by
    ``wavelet_ll_weight`` (low-frequency energy, the PSNR-side knob) and
    every detail subband by L1 weighted by ``wavelet_hf_weight``
    (structure, the SSIM-side knob).  With the feature disabled (default)
    or ``wavelet_weight == 0`` the computation is bit-identical to the
    objective without it, regardless of the remaining wavelet arguments.

    Expectile 项（``expectile_enabled`` 且 ``expectile_weight > 0`` 时激活，
    只作用于主尺度）：逐像素残差 d = pred - target，损失
    ``mean((1-tau)*d^2 if d > 0 else tau*d^2)``。tau > 0.5 时低估罚得更重、
    高估罚得更轻，等价于把条件分位从 0.5（中位数，L1/Charbonnier 的收敛
    点）往条件均值/更高分位推，直接针对"稀疏右偏目标被压幅度"的问题；
    tau = 0.5 时与纯 MSE 逐位相同。平滑可导（torch.where 分段二次）。

    Balanced MSE 项（``balanced_mse_enabled`` 且 ``balanced_mse_weight > 0``
    时激活，只作用于主尺度）：按目标边缘分布 p(y) 的倒数对平方误差重加权
    （CVPR 2022 arXiv:2203.16427 的直方图实现；论文原实现另需可学习噪声方
    差或 GMM，此处按本项目谱数据场景采用直方图倒密度重加权），稀少的高 y
    值获得更大权重，缓解普通 MSE 对右偏分布的高值低估。p(y) 由构造时传入
    的 ``target_histogram``（长度 bins 或 bins+1 的归一化直方图，bins 对应
    [0,1] 均分；长度 bins+1 时末条对应 y == 1.0 的闭合上界落点）给出，逐
    像素查表后权重在样本内归一到均值 1（保持有效学习率稳定）。未提供直方
    图时该项退化为纯 MSE，``LossOutput.details`` 标注
    ``balanced_mse_inactive_reason == "no histogram"``。
    """

    DEFAULT_ORGAN_WEIGHTS: ClassVar[Mapping[str, float]] = {
        "colon": 0.167,
        "liver": 0.854,
        "stomach": 4.182,
    }

    def __init__(
        self,
        charbonnier: float = 0.40,
        ssim: float = 0.35,
        ms_ssim: float = 0.10,
        gradient: float = 0.10,
        frequency: float = 0.05,
        structure_weight_alpha: float = 1.0,
        correlation: float = 0.02,
        prototype_activation: float = 0.001,
        prototype_diversity: float = 0.001,
        deep_supervision_weights: Sequence[float] = (1.0, 0.5, 0.25),
        task_weights: Mapping[str, float] | None = None,
        auto_balance: bool = False,
        auto_balance_decay: float = 0.99,
        data_range: float = 1.0,
        organ_weights: Mapping[str, float] | None = None,
        organ_weight_alpha: float = 1.0,
        organ_weight_enabled: bool = False,
        wavelet_weight: float = 0.0,
        wavelet_ll_weight: float = 0.6,
        wavelet_hf_weight: float = 0.4,
        wavelet_levels: int = 2,
        wavelet_enabled: bool = False,
        expectile_tau: float = 0.5,
        expectile_weight: float = 0.0,
        expectile_enabled: bool = False,
        balanced_mse_weight: float = 0.0,
        balanced_mse_enabled: bool = False,
        balanced_mse_bins: int = 256,
        target_histogram: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.weights = LossWeights(
            charbonnier=charbonnier,
            ssim=ssim,
            ms_ssim=ms_ssim,
            gradient=gradient,
            frequency=frequency,
            correlation=correlation,
            prototype_activation=prototype_activation,
            prototype_diversity=prototype_diversity,
        )
        self.weights.validate()
        if structure_weight_alpha < 0.0:
            raise ValueError("structure_weight_alpha cannot be negative")
        if not deep_supervision_weights or any(weight <= 0.0 for weight in deep_supervision_weights):
            raise ValueError("Deep supervision weights must be positive")
        if not 0.0 <= auto_balance_decay < 1.0:
            raise ValueError("auto_balance_decay must be in [0, 1)")
        if task_weights is not None and any(weight <= 0.0 for weight in task_weights.values()):
            raise ValueError("Task weights must be positive")
        if organ_weight_alpha < 0.0:
            raise ValueError("organ_weight_alpha cannot be negative")
        if organ_weights is not None and any(weight <= 0.0 for weight in organ_weights.values()):
            raise ValueError("Organ weights must be positive")
        if wavelet_weight < 0.0:
            raise ValueError("wavelet_weight cannot be negative")
        if wavelet_ll_weight < 0.0 or wavelet_hf_weight < 0.0:
            raise ValueError("Wavelet sub-band weights cannot be negative")
        if not 1 <= wavelet_levels <= 3:
            raise ValueError("wavelet_levels must be within [1, 3]")
        # ---- 新增参数校验（expectile / balanced MSE）----
        if not 0.0 < expectile_tau < 1.0:
            raise ValueError("expectile_tau must be within (0, 1)")
        if expectile_weight < 0.0:
            raise ValueError("expectile_weight cannot be negative")
        if balanced_mse_weight < 0.0:
            raise ValueError("balanced_mse_weight cannot be negative")
        if balanced_mse_bins < 1:
            raise ValueError("balanced_mse_bins must be positive")

        self.structure_weight_alpha = float(structure_weight_alpha)
        self.deep_supervision_weights = tuple(float(weight) for weight in deep_supervision_weights)
        self.task_weights = dict(task_weights or {})
        self.auto_balance = bool(auto_balance)
        self.auto_balance_decay = float(auto_balance_decay)
        self.organ_weight_enabled = bool(organ_weight_enabled)
        self.organ_weight_alpha = float(organ_weight_alpha)
        self.organ_weights = dict(
            self.DEFAULT_ORGAN_WEIGHTS if organ_weights is None else organ_weights
        )
        self._organ_weight_lookup = {
            str(name).strip().casefold(): float(weight)
            for name, weight in self.organ_weights.items()
        }
        self.wavelet_weight = float(wavelet_weight)
        self.wavelet_ll_weight = float(wavelet_ll_weight)
        self.wavelet_hf_weight = float(wavelet_hf_weight)
        self.wavelet_levels = int(wavelet_levels)
        self.wavelet_enabled = bool(wavelet_enabled)
        # ---- 新增属性（expectile / balanced MSE）----
        self.expectile_tau = float(expectile_tau)
        self.expectile_weight = float(expectile_weight)
        self.expectile_enabled = bool(expectile_enabled)
        self.balanced_mse_weight = float(balanced_mse_weight)
        self.balanced_mse_enabled = bool(balanced_mse_enabled)
        self.balanced_mse_bins = int(balanced_mse_bins)
        # 直方图以普通属性存放（不注册 buffer）：它是 config 级输入，随构造
        # 重建，避免改变 state_dict 键集（checkpoint 格式不变，R09 兼容）
        self._balanced_mse_histogram: Tensor | None = self._prepare_target_histogram(
            target_histogram, self.balanced_mse_bins
        )
        self._loss_ema: dict[str, float] = {}
        self.charbonnier_loss = CharbonnierLoss()
        self.ssim_loss = SSIMLoss(data_range=data_range)
        self.ms_ssim_loss = MSSSIMLoss(data_range=data_range)
        self.gradient_loss = GradientLoss()
        self.frequency_loss = FrequencyAmplitudeLoss()
        self.prototype_loss = PrototypeRegularization()

    @staticmethod
    def _prepare_target_histogram(
        target_histogram: Sequence[float] | None,
        bins: int,
    ) -> Tensor | None:
        """校验并归一化 p(y) 直方图；None 原样返回（该项退化为纯 MSE）。"""

        if target_histogram is None:
            return None
        values = torch.tensor([float(value) for value in target_histogram], dtype=torch.float32)
        if values.numel() not in (bins, bins + 1):
            raise ValueError(
                "target_histogram length must be balanced_mse_bins or balanced_mse_bins + 1, "
                f"got {values.numel()} for bins={bins}"
            )
        if not torch.isfinite(values).all() or (values < 0.0).any():
            raise ValueError("target_histogram entries must be finite and non-negative")
        total = values.sum()
        if total <= 0.0:
            raise ValueError("target_histogram must carry positive mass")
        # 内部按总质量归一：最终逐样本权重还会再归一到均值 1，此处容错轻微未归一输入
        return values / total

    @property
    def wavelet_active(self) -> bool:
        """Wavelet supervision runs only when explicitly enabled with a positive weight."""

        return self.wavelet_enabled and self.wavelet_weight > 0.0

    @property
    def expectile_active(self) -> bool:
        """Expectile 项只在显式开启且权重为正时运行。"""

        return self.expectile_enabled and self.expectile_weight > 0.0

    @property
    def balanced_mse_active(self) -> bool:
        """Balanced MSE 项只在显式开启且权重为正时运行（无直方图时退化为纯 MSE）。"""

        return self.balanced_mse_enabled and self.balanced_mse_weight > 0.0

    @property
    def balanced_mse_inactive_reason(self) -> str | None:
        """Balanced MSE 未获得边缘分布 p(y) 时的退化原因；正常激活时为 None。"""

        if self.balanced_mse_active and self._balanced_mse_histogram is None:
            return "no histogram"
        return None

    def get_extra_state(self) -> dict[str, dict[str, float]]:
        """Include optional task-loss EMA values in module checkpoints."""

        return {"loss_ema": dict(self._loss_ema)}

    def set_extra_state(self, state: Mapping[str, Mapping[str, float]]) -> None:
        values = state.get("loss_ema", {})
        self._loss_ema = {str(name): float(value) for name, value in values.items()}

    def _task_scale(self, task: str, detached_loss: float, mean_loss: float) -> float:
        configured = self.task_weights.get(task, 1.0)
        if not self.auto_balance:
            return configured
        previous = self._loss_ema.get(task, detached_loss)
        if self.training:
            updated = self.auto_balance_decay * previous + (1.0 - self.auto_balance_decay) * detached_loss
            self._loss_ema[task] = updated
        else:
            updated = previous
        return configured * mean_loss / max(updated, 1e-8)

    def _single_scale_terms(
        self,
        prediction: Tensor,
        target: Tensor,
    ) -> dict[str, Tensor]:
        if prediction.shape != target.shape:
            raise ValueError(
                f"Prediction and target shapes differ after resize: "
                f"{tuple(prediction.shape)} vs {tuple(target.shape)}"
            )
        zero = prediction.sum() * 0.0
        terms = {name: zero for name in ("charbonnier", "ssim", "ms_ssim", "gradient", "frequency")}
        if self.weights.charbonnier > 0.0:
            structure = structure_weight_map(target, self.structure_weight_alpha)
            terms["charbonnier"] = self.charbonnier_loss(prediction, target, structure)
        if self.weights.ssim > 0.0:
            terms["ssim"] = self.ssim_loss(prediction, target)
        if self.weights.ms_ssim > 0.0:
            terms["ms_ssim"] = self.ms_ssim_loss(prediction, target)
        if self.weights.gradient > 0.0:
            terms["gradient"] = self.gradient_loss(prediction, target)
        if self.weights.frequency > 0.0:
            terms["frequency"] = self.frequency_loss(prediction, target)
        return terms

    def _single_scale_sample_terms(
        self,
        prediction: Tensor,
        target: Tensor,
    ) -> dict[str, Tensor]:
        """Per-sample values (shape ``(B,)``) for every reconstruction term.

        Used only when organ reweighting is active.  Every sub-loss reduces
        by batch mean over sample-independent computations, so slicing along
        the batch dimension yields exact per-sample values.  Terms with zero
        weight return graph-free zeros to keep diagnostic keys aligned.
        """

        if prediction.shape != target.shape:
            raise ValueError(
                f"Prediction and target shapes differ after resize: "
                f"{tuple(prediction.shape)} vs {tuple(target.shape)}"
            )
        batch = prediction.shape[0]
        zero = prediction.new_zeros(batch, dtype=torch.float32)
        terms = {name: zero for name in ("charbonnier", "ssim", "ms_ssim", "gradient", "frequency")}
        if self.weights.charbonnier > 0.0:
            structure = structure_weight_map(target, self.structure_weight_alpha)
            terms["charbonnier"] = torch.stack(
                [
                    self.charbonnier_loss(
                        prediction[index : index + 1],
                        target[index : index + 1],
                        structure[index : index + 1],
                    )
                    for index in range(batch)
                ]
            )
        if self.weights.ssim > 0.0:
            terms["ssim"] = torch.stack(
                [
                    self.ssim_loss(prediction[index : index + 1], target[index : index + 1])
                    for index in range(batch)
                ]
            )
        if self.weights.ms_ssim > 0.0:
            terms["ms_ssim"] = torch.stack(
                [
                    self.ms_ssim_loss(prediction[index : index + 1], target[index : index + 1])
                    for index in range(batch)
                ]
            )
        if self.weights.gradient > 0.0:
            terms["gradient"] = torch.stack(
                [
                    self.gradient_loss(prediction[index : index + 1], target[index : index + 1])
                    for index in range(batch)
                ]
            )
        if self.weights.frequency > 0.0:
            terms["frequency"] = torch.stack(
                [
                    self.frequency_loss(prediction[index : index + 1], target[index : index + 1])
                    for index in range(batch)
                ]
            )
        return terms

    def _wavelet_terms(
        self,
        prediction: Tensor,
        target: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Batch-mean Haar-band L1 terms: LL isolates low-frequency (PSNR-side) energy.

        Detail bands sum their L1 values, so ``wavelet_hf_weight`` is the per-band
        weight and the total detail mass grows with ``wavelet_levels`` (3 bands per
        level).  Both returned values already carry their sub-band weights.
        """

        if prediction.shape != target.shape:
            raise ValueError(
                f"Prediction and target shapes differ for wavelet decomposition: "
                f"{tuple(prediction.shape)} vs {tuple(target.shape)}"
            )
        with float32_context(prediction):
            prediction_ll, prediction_details = _haar_decompose(
                prediction.float(), self.wavelet_levels
            )
            target_ll, target_details = _haar_decompose(target.float(), self.wavelet_levels)
            ll_value = F.l1_loss(prediction_ll, target_ll) * self.wavelet_ll_weight
            detail_value = sum(
                F.l1_loss(prediction_band, target_band)
                for prediction_band, target_band in zip(prediction_details, target_details)
            ) * self.wavelet_hf_weight
            return ll_value, detail_value

    def _wavelet_sample_terms(
        self,
        prediction: Tensor,
        target: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Per-sample values (shape ``(B,)``) of the weighted wavelet terms.

        Used only when organ reweighting is active, mirroring
        :meth:`_single_scale_sample_terms`: the Haar decomposition is
        sample-independent, so per-sample L1 means slice exactly along the
        batch dimension.  Both returned values already carry their sub-band
        weights.
        """

        if prediction.shape != target.shape:
            raise ValueError(
                f"Prediction and target shapes differ for wavelet decomposition: "
                f"{tuple(prediction.shape)} vs {tuple(target.shape)}"
            )
        with float32_context(prediction):
            prediction_ll, prediction_details = _haar_decompose(
                prediction.float(), self.wavelet_levels
            )
            target_ll, target_details = _haar_decompose(target.float(), self.wavelet_levels)

            def flatten(band: Tensor) -> Tensor:
                return band.flatten(1).mean(dim=1)

            ll_value = flatten((prediction_ll - target_ll).abs()) * self.wavelet_ll_weight
            detail_value = None
            for prediction_band, target_band in zip(prediction_details, target_details):
                band = flatten((prediction_band - target_band).abs())
                detail_value = band if detail_value is None else detail_value + band
            if detail_value is None:  # levels >= 1 guarantees details exist
                detail_value = ll_value * 0.0
            return ll_value, detail_value * self.wavelet_hf_weight

    # ------------------------------------------------------------------
    # 新增损失项：Expectile 与 Balanced MSE（均只作用于主尺度）
    # ------------------------------------------------------------------

    def _expectile_value(
        self,
        prediction: Tensor,
        target: Tensor,
    ) -> Tensor:
        """Batch-mean expectile（非对称 L2 / NNLS）值。

        残差 d = pred - target：d > 0（预测偏高）取系数 1-tau，d <= 0（预测
        偏低）取系数 tau —— 这是 expectile/非对称最小二乘的标准约定（残差定
        义为 pred-target 时，低估罚 tau、高估罚 1-tau），tau > 0.5 时低估罚
        得更重，估计点整体上移。tau = 0.5 时系数恒为 0.5，0.5*d^2 与 d^2 逐
        位相同（乘 2 的负幂无舍入），结果与纯 MSE 逐位一致。
        """

        if prediction.shape != target.shape:
            raise ValueError(
                f"Prediction and target shapes differ for expectile: "
                f"{tuple(prediction.shape)} vs {tuple(target.shape)}"
            )
        with float32_context(prediction):
            residual = prediction.float() - target.float()
            coefficient = torch.where(residual > 0.0, 1.0 - self.expectile_tau, self.expectile_tau)
            return (coefficient * residual.square()).mean()

    def _expectile_sample_terms(
        self,
        prediction: Tensor,
        target: Tensor,
    ) -> Tensor:
        """Per-sample values (shape ``(B,)``) of the expectile term.

        Used only when organ reweighting is active, mirroring
        :meth:`_wavelet_sample_terms`: the computation is sample-independent,
        so per-sample means slice exactly along the batch dimension.
        """

        if prediction.shape != target.shape:
            raise ValueError(
                f"Prediction and target shapes differ for expectile: "
                f"{tuple(prediction.shape)} vs {tuple(target.shape)}"
            )
        with float32_context(prediction):
            residual = prediction.float() - target.float()
            coefficient = torch.where(residual > 0.0, 1.0 - self.expectile_tau, self.expectile_tau)
            return (coefficient * residual.square()).flatten(1).mean(dim=1)

    def _balanced_mse_sample_terms(
        self,
        prediction: Tensor,
        target: Tensor,
    ) -> Tensor:
        """Per-sample histogram-reweighted MSE values (shape ``(B,)``)。

        w(y) = 1 / (p̂(y) + eps)：p̂ 由 ``target_histogram`` 分箱查询（目标
        值按 [0,1] 均分 ``balanced_mse_bins`` 段，长度 bins+1 时末条对应
        y == 1.0 的闭合上界落点），逐样本把权重归一到均值 1，保持有效学习
        率稳定并与 organ 逐样本路径严格一致。无直方图时权重恒为 1，精确退
        化为纯 MSE（forward 会在 details 里标注 ``balanced_mse_inactive_reason``）。
        """

        if prediction.shape != target.shape:
            raise ValueError(
                f"Prediction and target shapes differ for balanced MSE: "
                f"{tuple(prediction.shape)} vs {tuple(target.shape)}"
            )
        with float32_context(prediction):
            squared = (prediction.float() - target.float()).square()
            flat_squared = squared.flatten(1)
            histogram = self._balanced_mse_histogram
            if histogram is None:
                return flat_squared.mean(dim=1)
            histogram = histogram.to(device=squared.device)
            # 目标值 → 直方图下标；clamp 兼容 y 轻微越界与 y == 1.0 的上界闭合
            lookup = (target.float().clamp(0.0, 1.0) * self.balanced_mse_bins).long()
            lookup.clamp_(0, histogram.numel() - 1)
            density = histogram[lookup]
            weight = 1.0 / (density + _BALANCED_MSE_DENSITY_EPS)
            weight = weight / weight.flatten(1).mean(dim=1, keepdim=True).clamp_min(1e-12)
            return (weight * squared).flatten(1).mean(dim=1)

    def _balanced_mse_value(
        self,
        prediction: Tensor,
        target: Tensor,
    ) -> Tensor:
        """Batch-mean of the per-sample balanced MSE（与 organ 逐样本路径严格一致）。"""

        return self._balanced_mse_sample_terms(prediction, target).mean()

    def _resolve_organ_weights(
        self,
        organ: Sequence[str],
        batch_size: int,
        device: torch.device,
    ) -> Tensor:
        """Map organ labels to alpha-powered weights normalized to batch mean 1.

        Normalizing by the in-batch mean keeps ``weights.sum() == batch_size``
        so the effective learning rate does not drift with the raw weight
        magnitudes, while the relative organ ratios stay intact.
        """

        if len(organ) != batch_size:
            raise ValueError(
                f"Organ sequence length {len(organ)} does not match batch size {batch_size}"
            )
        values: list[float] = []
        for name in organ:
            key = str(name).strip().casefold()
            if key not in self._organ_weight_lookup:
                available = ", ".join(sorted(self._organ_weight_lookup))
                raise KeyError(f"Missing organ weight for {name!r}; available: {available}")
            values.append(self._organ_weight_lookup[key] ** self.organ_weight_alpha)
        weights = torch.tensor(values, device=device, dtype=torch.float32)
        return weights / weights.mean()

    def _organ_weighted_correlation(
        self,
        predictions: Mapping[str, Tensor],
        targets: Mapping[str, Tensor],
        organ_weight: Tensor | None,
    ) -> Tensor:
        if organ_weight is None:
            return task_correlation_loss(predictions, targets)
        per_sample = torch.stack(
            [
                task_correlation_loss(
                    {name: value[index : index + 1] for name, value in predictions.items()},
                    {name: value[index : index + 1] for name, value in targets.items()},
                )
                for index in range(organ_weight.shape[0])
            ]
        )
        return (per_sample * organ_weight.to(per_sample.dtype)).mean()

    def forward(
        self,
        output: RestorationOutput | Mapping[str, Any] | Tensor,
        targets: Mapping[str, Tensor] | Tensor,
        *,
        organ: Sequence[str] | None = None,
    ) -> LossOutput:
        """Composite loss; pass per-sample ``organ`` labels to activate reweighting."""

        predictions, deep_supervision, prototype_features, prototype_banks = _extract_predictions(
            output
        )
        if not predictions or any(not isinstance(value, Tensor) for value in predictions.values()):
            raise ValueError("Predictions must be a non-empty mapping of tensors")
        aligned_targets = _align_targets(targets, tuple(predictions))
        reference = next(iter(predictions.values()))
        organ_active = self.organ_weight_enabled and organ is not None
        wavelet_active = self.wavelet_active
        expectile_active = self.expectile_active
        balanced_mse_active = self.balanced_mse_active
        organ_weight: Tensor | None = None
        if organ_active:
            organ_weight = self._resolve_organ_weights(organ, reference.shape[0], reference.device)
        components: dict[str, Tensor] = {}
        per_task: dict[str, Tensor] = {}
        details: dict[str, Any] = {}
        if balanced_mse_active and self._balanced_mse_histogram is None:
            # 显式退化：没有 p(y) 直方图时 Balanced MSE 项退化为纯 MSE，不静默出错
            details["balanced_mse_inactive_reason"] = "no histogram"

        reconstruction_names = ("charbonnier", "ssim", "ms_ssim", "gradient", "frequency")
        for task, full_prediction in predictions.items():
            scale_predictions = dict(deep_supervision.get(task, {}))
            scale_predictions[full_prediction.shape[-2]] = full_prediction
            ordered = sorted(
                scale_predictions.values(),
                key=lambda tensor: tensor.shape[-2] * tensor.shape[-1],
                reverse=True,
            )
            task_loss = full_prediction.sum() * 0.0
            sample_task_loss: Tensor | None = None
            if organ_active:
                sample_task_loss = reference.new_zeros(full_prediction.shape[0], dtype=torch.float32)
            for scale_index, scale_prediction in enumerate(ordered):
                scale_weight = (
                    self.deep_supervision_weights[scale_index]
                    if scale_index < len(self.deep_supervision_weights)
                    else self.deep_supervision_weights[-1] * 0.5 ** (
                        scale_index - len(self.deep_supervision_weights) + 1
                    )
                )
                target = aligned_targets[task]
                if target.shape[-2:] != scale_prediction.shape[-2:]:
                    target = F.interpolate(target, size=scale_prediction.shape[-2:], mode="area")
                resolution = f"{scale_prediction.shape[-2]}x{scale_prediction.shape[-1]}"
                if organ_active and sample_task_loss is not None:
                    # 逐样本路径：w 乘在该样本全部重建项之和上，分母恒为 B
                    sample_terms = self._single_scale_sample_terms(scale_prediction, target)
                    scale_samples: Tensor | None = None
                    for name in reconstruction_names:
                        value = sample_terms[name]
                        components[f"{task}/{resolution}/{name}"] = value.mean()
                        weight = getattr(self.weights, name)
                        if weight > 0.0:
                            contribution = value * weight
                            scale_samples = (
                                contribution if scale_samples is None else scale_samples + contribution
                            )
                    if scale_samples is not None:
                        sample_task_loss = sample_task_loss + scale_weight * scale_samples
                else:
                    terms = self._single_scale_terms(scale_prediction, target)
                    scale_total = scale_prediction.sum() * 0.0
                    for name in reconstruction_names:
                        value = terms[name]
                        components[f"{task}/{resolution}/{name}"] = value
                        scale_total = scale_total + getattr(self.weights, name) * value
                    task_loss = task_loss + scale_weight * scale_total
            if wavelet_active:
                # 小波分层监督只作用于主尺度（与 prediction 同分辨率），不碰 deep supervision
                target = aligned_targets[task]
                if target.shape[-2:] != full_prediction.shape[-2:]:
                    target = F.interpolate(target, size=full_prediction.shape[-2:], mode="area")
                if organ_active and sample_task_loss is not None:
                    # 逐样本路径：小波项同样进入 organ 加权之前
                    sample_ll, sample_hf = self._wavelet_sample_terms(full_prediction, target)
                    wavelet_ll = sample_ll.mean()
                    wavelet_hf = sample_hf.mean()
                    sample_task_loss = sample_task_loss + self.wavelet_weight * (
                        sample_ll + sample_hf
                    )
                else:
                    wavelet_ll, wavelet_hf = self._wavelet_terms(full_prediction, target)
                    task_loss = task_loss + self.wavelet_weight * (wavelet_ll + wavelet_hf)
                full_resolution = f"{full_prediction.shape[-2]}x{full_prediction.shape[-1]}"
                components[f"{task}/{full_resolution}/wavelet_ll"] = wavelet_ll
                components[f"{task}/{full_resolution}/wavelet_hf"] = wavelet_hf
                components[f"{task}/{full_resolution}/wavelet_total"] = (
                    self.wavelet_weight * (wavelet_ll + wavelet_hf)
                )
            if expectile_active:
                # Expectile 只作用于主尺度（与 prediction 同分辨率），不碰 deep supervision
                target = aligned_targets[task]
                if target.shape[-2:] != full_prediction.shape[-2:]:
                    target = F.interpolate(target, size=full_prediction.shape[-2:], mode="area")
                if organ_active and sample_task_loss is not None:
                    # 逐样本路径：expectile 项同样进入 organ 加权之前
                    sample_expectile = self._expectile_sample_terms(full_prediction, target)
                    expectile_value = sample_expectile.mean()
                    sample_task_loss = sample_task_loss + self.expectile_weight * sample_expectile
                else:
                    expectile_value = self._expectile_value(full_prediction, target)
                    task_loss = task_loss + self.expectile_weight * expectile_value
                full_resolution = f"{full_prediction.shape[-2]}x{full_prediction.shape[-1]}"
                components[f"{task}/{full_resolution}/expectile"] = expectile_value
                components[f"{task}/{full_resolution}/expectile_total"] = (
                    self.expectile_weight * expectile_value
                )
            if balanced_mse_active:
                # Balanced MSE 只作用于主尺度（与 prediction 同分辨率），不碰 deep supervision
                target = aligned_targets[task]
                if target.shape[-2:] != full_prediction.shape[-2:]:
                    target = F.interpolate(target, size=full_prediction.shape[-2:], mode="area")
                if organ_active and sample_task_loss is not None:
                    # 逐样本路径：Balanced MSE 项同样进入 organ 加权之前
                    sample_balanced = self._balanced_mse_sample_terms(full_prediction, target)
                    balanced_value = sample_balanced.mean()
                    sample_task_loss = sample_task_loss + self.balanced_mse_weight * sample_balanced
                else:
                    balanced_value = self._balanced_mse_value(full_prediction, target)
                    task_loss = task_loss + self.balanced_mse_weight * balanced_value
                full_resolution = f"{full_prediction.shape[-2]}x{full_prediction.shape[-1]}"
                components[f"{task}/{full_resolution}/balanced_mse"] = balanced_value
                components[f"{task}/{full_resolution}/balanced_mse_total"] = (
                    self.balanced_mse_weight * balanced_value
                )
            if organ_active and sample_task_loss is not None and organ_weight is not None:
                per_task[task] = (sample_task_loss * organ_weight.to(sample_task_loss.dtype)).mean()
            else:
                per_task[task] = task_loss

        detached_losses = {task: float(value.detach()) for task, value in per_task.items()}
        detached_mean = sum(detached_losses.values()) / len(detached_losses)
        scales = {
            task: self._task_scale(task, detached_losses[task], detached_mean)
            for task in per_task
        }
        scale_sum = sum(scales.values())
        total = sum(per_task[task] * scales[task] for task in per_task) / scale_sum

        correlation_value = (
            self._organ_weighted_correlation(predictions, aligned_targets, organ_weight)
            if self.weights.correlation > 0.0
            else _zero_from_predictions(predictions)
        )
        components["correlation"] = correlation_value
        total = total + self.weights.correlation * correlation_value

        zero = _zero_from_predictions(predictions)
        prototype_enabled = (
            self.weights.prototype_activation > 0.0 or self.weights.prototype_diversity > 0.0
        )
        if prototype_enabled and prototype_features and prototype_banks:
            prototype_terms = self.prototype_loss(prototype_features, prototype_banks)
            activation_value = prototype_terms.activation
            diversity_value = prototype_terms.diversity
        else:
            activation_value = zero
            diversity_value = zero
        components["prototype_activation"] = activation_value
        components["prototype_diversity"] = diversity_value
        total = total + self.weights.prototype_activation * activation_value
        total = total + self.weights.prototype_diversity * diversity_value
        if organ_weight is not None:
            components["organ_weight_mean"] = organ_weight.mean()
            components["organ_weight_max"] = organ_weight.max()
        components["total"] = total
        return LossOutput(total=total, components=components, per_task=per_task, details=details)
