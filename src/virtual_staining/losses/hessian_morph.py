"""Hessian second-order morphology loss."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def hessian_morph_loss(pred: Tensor, target: Tensor) -> Tensor:
    if pred.ndim == 3:
        pred = pred.unsqueeze(1)
        target = target.unsqueeze(1)
    def conv3(t, k):
        return F.conv2d(t, k.view(1,1,3,3), padding=1)
    kxx = torch.tensor([[1.,-2.,1.],[1.,-2.,1.],[1.,-2.,1.]], device=pred.device, dtype=pred.dtype) / 3.0
    kyy = torch.tensor([[1.,1.,1.],[-2.,-2.,-2.],[1.,1.,1.]], device=pred.device, dtype=pred.dtype) / 3.0
    kxy = torch.tensor([[1.,0.,-1.],[0.,0.,0.],[-1.,0.,1.]], device=pred.device, dtype=pred.dtype) / 4.0
    px, pxy, py = conv3(pred, kxx), conv3(pred, kxy), conv3(pred, kyy)
    tx, txy, ty = conv3(target, kxx), conv3(target, kxy), conv3(target, kyy)
    return F.l1_loss(px, tx) + F.l1_loss(pxy, txy) + F.l1_loss(py, ty)

class HessianMorphLoss(torch.nn.Module):
    def forward(self, pred, target):
        return hessian_morph_loss(pred, target)
