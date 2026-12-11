"""Organ-aware Mixture-of-Experts heads for the multi-marker restorer.

Design notes
------------
The network is trained on three organs (colon / liver / stomach) whose tissue
morphology and staining statistics differ substantially, yet the shared NAF
backbone has no way to know which organ it is looking at.  This module adds a
soft-routed mixture of experts that:

* reuses ``NAFBlock`` so an expert is structurally identical to a decoder block
  and can therefore be *warm-started by copying* a trained decoder block
  (branch-and-perturb initialisation, as opposed to cold random init);
* perturbs the copies so the experts do not stay symmetric and can specialise;
* keeps a small ``residual_scale`` (default ``0.01``) so the initial output is
  "backbone + 1% expert correction" instead of a destructive rewrite -- this is
  what makes fine-tuning an already-submitted checkpoint safe;
* routes by looking at the image only (bottleneck features), never at metadata,
  so R06 "DAPI only input" stays satisfied at inference time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn

from .naf_blocks import NAFBlock


def _softmax_weights(logits: Tensor, dtype: torch.dtype) -> Tensor:
    """Return per-sample expert weights in ``dtype``."""

    return torch.softmax(logits.float(), dim=-1).to(dtype=dtype)


class SoftOrganGate(nn.Module):
    """Predict organ mixture weights from the bottleneck feature map.

    The gate sees only image evidence (no organ id, no file path), which keeps
    the inference contract at "DAPI in, prediction out".
    """

    def __init__(self, in_channels: int, expert_count: int, hidden: int = 64) -> None:
        super().__init__()
        if expert_count < 2:
            raise ValueError("expert_count must be at least two")
        if hidden < 1:
            raise ValueError("gate hidden size must be positive")
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, expert_count),
        )
        # Start near-uniform so no expert is favoured before any training.
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, bottleneck: Tensor) -> Tensor:
        return self.mlp(self.pool(bottleneck))


class OrganExpertBank(nn.Module):
    """A group of ``NAFBlock`` experts combined by soft routing weights."""

    def __init__(
        self,
        channels: int,
        expert_count: int,
        *,
        residual_scale_init: float = 1e-2,
    ) -> None:
        super().__init__()
        if expert_count < 2:
            raise ValueError("expert_count must be at least two")
        if residual_scale_init < 0.0:
            raise ValueError("residual_scale_init must be non-negative")
        self.expert_count = int(expert_count)
        self.experts = nn.ModuleList(NAFBlock(channels) for _ in range(expert_count))
        self.residual_scale = nn.Parameter(
            torch.full((1, channels, 1, 1), float(residual_scale_init))
        )

    @torch.no_grad()
    def warm_start_from(
        self,
        source: nn.Module,
        *,
        perturb_scale: float = 0.0,
        keep_first_exact: bool = True,
    ) -> None:
        """Copy ``source`` into every expert, then perturb all but the first.

        ``source`` must expose a ``state_dict`` whose keys and shapes match
        ``NAFBlock`` (that is the whole point of reusing the block).  Expert 0
        is kept bit-identical so the module starts as "the model we already
        submitted plus a tiny routed correction"; experts 1..n-1 receive
        multiplicative Gaussian jitter proportional to each tensor's own std,
        which breaks symmetry without moving far from the trained solution.
        """

        source_state = {k: v.detach().clone() for k, v in source.state_dict().items()}
        for index, expert in enumerate(self.experts):
            expert.load_state_dict(source_state, strict=True)
            if index == 0 and keep_first_exact:
                continue
            if perturb_scale <= 0.0:
                continue
            for parameter in expert.parameters():
                if not parameter.is_floating_point() or parameter.numel() == 0:
                    continue
                std = parameter.detach().std()
                if not torch.isfinite(std) or std <= 0.0:
                    continue
                parameter.add_(torch.randn_like(parameter) * perturb_scale * std)

        self._unblock_zero_residual_scales(keep_first_exact=keep_first_exact)

    @torch.no_grad()
    def _unblock_zero_residual_scales(self, *, keep_first_exact: bool = True) -> None:
        """Make sure the perturbed experts are actually trainable.

        ``NAFBlock`` scales its residual branch by ``gamma`` (and the first
        half by ``beta``), both zero-initialised so a freshly built block is the
        identity.  If we warm-start from such a block -- for example a decoder
        block that never left its initial state -- every parameter inside the
        expert receives exactly zero gradient and the branch silently stays
        dead.

        Nudge any all-zero scale to a small positive value so gradients can
        reach the expert body from the very first step.  Expert 0 is skipped
        when ``keep_first_exact`` is set: it is the frozen fallback that keeps
        the original model's behaviour, so it is allowed to stay an identity.

        A *trained* source never triggers this: its scales already moved away
        from zero during the original run.
        """

        for index, expert in enumerate(self.experts):
            if index == 0 and keep_first_exact:
                continue
            for name in ("beta", "gamma"):
                scale = getattr(expert, name, None)
                if scale is None or not isinstance(scale, torch.nn.Parameter):
                    continue
                if torch.count_nonzero(scale) == 0:
                    scale.fill_(1e-2)

    def forward(self, inputs: Tensor, weights: Tensor) -> Tensor:
        if weights.shape[0] != inputs.shape[0]:
            raise ValueError(
                "Routing weights must have one row per sample, "
                f"got {tuple(weights.shape)} for batch {inputs.shape[0]}"
            )
        if weights.shape[1] != self.expert_count:
            raise ValueError(
                f"Routing weights must have {self.expert_count} columns, got {weights.shape[1]}"
            )
        updates = torch.stack([expert(inputs) for expert in self.experts], dim=1)
        mixed = (updates * weights[:, :, None, None, None]).sum(dim=1)
        return inputs + mixed * self.residual_scale


class OrganMixtureOfExperts(nn.Module):
    """One gate plus one expert bank per decoder stage.

    The gate is evaluated once on the bottleneck and reused for every stage, so
    all stages of a single image agree on which organ they are reconstructing.
    """

    def __init__(
        self,
        bottleneck_channels: int,
        stage_channels: Sequence[int],
        *,
        expert_count: int = 3,
        gate_hidden: int = 64,
        residual_scale_init: float = 1e-2,
    ) -> None:
        super().__init__()
        channels = tuple(int(value) for value in stage_channels)
        if not channels:
            raise ValueError("stage_channels must not be empty")
        if any(value < 1 for value in channels):
            raise ValueError("stage_channels must all be positive")
        self.expert_count = int(expert_count)
        self.gate = SoftOrganGate(bottleneck_channels, self.expert_count, hidden=gate_hidden)
        self.banks = nn.ModuleList(
            OrganExpertBank(value, self.expert_count, residual_scale_init=residual_scale_init)
            for value in channels
        )

    def routing_weights(self, bottleneck: Tensor) -> Tensor:
        return _softmax_weights(self.gate(bottleneck), bottleneck.dtype)

    def forward(
        self,
        features: Tensor,
        weights: Tensor,
        stage: int,
    ) -> Tensor:
        if stage < 0 or stage >= len(self.banks):
            raise IndexError(f"stage {stage} out of range for {len(self.banks)} banks")
        return self.banks[stage](features, weights)

    def routing_summary(self, bottleneck: Tensor) -> dict[str, Tensor]:
        """Deterministic diagnostics: weights plus the argmax organ index."""

        weights = self.routing_weights(bottleneck)
        return {
            "weights": weights,
            "choice": weights.argmax(dim=-1),
            "entropy": -(weights.clamp_min(1e-8).log() * weights).sum(dim=-1),
        }


ORGAN_EXPERT_KEYS = frozenset(
    {
        "enabled",
        "expert_count",
        "gate_hidden",
        "residual_scale_init",
        "perturb_scale",
        "keep_first_exact",
        "warm_start_from",
        "stages",
    }
)


def parse_organ_expert_options(
    raw: Mapping[str, object] | None,
) -> dict[str, object]:
    """Validate and normalise the ``model.organ_experts`` config block."""

    if raw is None:
        return {"enabled": False}
    if not isinstance(raw, Mapping):
        raise TypeError("organ_experts must be a mapping or None")
    unknown = sorted(set(raw) - ORGAN_EXPERT_KEYS)
    if unknown:
        raise ValueError(f"Unsupported organ_experts keys: {', '.join(unknown)}")

    enabled = bool(raw.get("enabled", False))
    expert_count = int(raw.get("expert_count", 3))
    gate_hidden = int(raw.get("gate_hidden", 64))
    residual_scale_init = float(raw.get("residual_scale_init", 1e-2))
    perturb_scale = float(raw.get("perturb_scale", 1e-2))
    keep_first_exact = bool(raw.get("keep_first_exact", True))

    if enabled:
        if expert_count < 2:
            raise ValueError("organ_experts.expert_count must be >= 2")
        if gate_hidden < 1:
            raise ValueError("organ_experts.gate_hidden must be positive")
        if residual_scale_init < 0.0:
            raise ValueError("organ_experts.residual_scale_init must be non-negative")
        if perturb_scale < 0.0:
            raise ValueError("organ_experts.perturb_scale must be non-negative")

    warm_start_from = raw.get("warm_start_from")
    if warm_start_from is not None and not isinstance(warm_start_from, str):
        raise TypeError("organ_experts.warm_start_from must be a string or None")

    stages = raw.get("stages")
    parsed_stages: tuple[int, ...] | None = None
    if stages is not None:
        parsed_stages = tuple(int(value) for value in stages)  # type: ignore[arg-type]
        if any(value < 0 for value in parsed_stages):
            raise ValueError("organ_experts.stages must be non-negative indices")
        if len(set(parsed_stages)) != len(parsed_stages):
            raise ValueError("organ_experts.stages must not contain duplicates")

    return {
        "enabled": enabled,
        "expert_count": expert_count,
        "gate_hidden": gate_hidden,
        "residual_scale_init": residual_scale_init,
        "perturb_scale": perturb_scale,
        "keep_first_exact": keep_first_exact,
        "warm_start_from": warm_start_from,
        "stages": parsed_stages,
    }
