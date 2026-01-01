# utils/dg_losses.py

import torch


def _compute_covariance(feat: torch.Tensor) -> torch.Tensor:
    
    n = feat.size(0)
    if n <= 1:
        f = feat.size(1)
        return torch.zeros((f, f), device=feat.device, dtype=feat.dtype)

    mean = feat.mean(dim=0, keepdim=True)           # (1, F)
    xm = feat - mean                                # (N, F)
    cov = (xm.t() @ xm) / (n - 1)                   # (F, F)
    return cov


def coral_loss(features: torch.Tensor, domains: torch.Tensor) -> torch.Tensor:
    
    device = features.device
    dom_ids = domains.unique()

    if dom_ids.numel() < 2:
        return torch.tensor(0.0, device=device, dtype=features.dtype)

    d0, d1 = dom_ids[0].item(), dom_ids[1].item()

    f0 = features[domains == d0]
    f1 = features[domains == d1]

    if f0.size(0) < 2 or f1.size(0) < 2:
        return torch.tensor(0.0, device=device, dtype=features.dtype)

    cov0 = _compute_covariance(f0)
    cov1 = _compute_covariance(f1)

    diff = cov0 - cov1
    loss = (diff ** 2).mean()
    return loss
