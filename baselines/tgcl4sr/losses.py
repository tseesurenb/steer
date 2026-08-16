"""TGCL4SR Loss Functions."""

import torch
import torch.nn.functional as F


def cosine_sim_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute cosine similarity between all rows of a and b."""
    a_norm = F.normalize(a, dim=-1)
    b_norm = F.normalize(b, dim=-1)
    return torch.matmul(a_norm, b_norm.t())


def info_nce_loss(z1: torch.Tensor, z2: torch.Tensor, tau: float) -> torch.Tensor:
    """InfoNCE contrastive loss.

    Args:
        z1, z2: Embedding tensors [batch_size, dim]
        tau: Temperature parameter

    Returns:
        InfoNCE loss scalar
    """
    sims = cosine_sim_matrix(z1, z2) / tau
    exp_sims = torch.exp(sims)
    pos = torch.diag(exp_sims)
    denom = exp_sims.sum(dim=1)
    loss = -torch.log(pos / denom + 1e-8)
    return loss.mean()


def tgcl_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    z1p: torch.Tensor,
    z2p: torch.Tensor,
    tau: float,
    tau_p: float,
) -> torch.Tensor:
    """TGCL contrastive loss = SGCL + DGCL.

    SGCL (Static Graph Contrastive Learning): Aligns two subgraph views
    DGCL (Dynamic Graph Contrastive Learning): Aligns original vs perturbed views

    Args:
        z1, z2: Embeddings from two subgraph views
        z1p, z2p: Embeddings from perturbed subgraph views
        tau: Temperature for SGCL
        tau_p: Temperature for DGCL

    Returns:
        Combined SGCL + DGCL loss
    """
    loss_sgcl = info_nce_loss(z1, z2, tau)
    loss_dgcl_1 = info_nce_loss(z1, z1p, tau_p)
    loss_dgcl_2 = info_nce_loss(z2, z2p, tau_p)
    loss_dgcl = 0.5 * (loss_dgcl_1 + loss_dgcl_2)
    return loss_sgcl + loss_dgcl


def _pairwise_squared_dist(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute pairwise squared Euclidean distance (MPS-compatible).

    Uses the identity: ||x-y||^2 = ||x||^2 + ||y||^2 - 2*x.y
    """
    x_sq = (x ** 2).sum(dim=-1, keepdim=True)  # [N, 1]
    y_sq = (y ** 2).sum(dim=-1, keepdim=True)  # [M, 1]
    xy = torch.matmul(x, y.t())  # [N, M]
    return x_sq + y_sq.t() - 2 * xy  # [N, M]


def mmd_loss(x: torch.Tensor, y: torch.Tensor, rho: float = 1.0) -> torch.Tensor:
    """Maximum Mean Discrepancy (MMD) loss with RBF kernel.

    Aligns distributions of graph and sequence representations.

    Args:
        x, y: Embedding tensors to align
        rho: RBF kernel bandwidth

    Returns:
        MMD loss scalar
    """
    if x.numel() == 0 or y.numel() == 0:
        return torch.tensor(0.0, device=x.device)

    # Use custom pairwise distance (MPS-compatible, avoids torch.cdist)
    xx = _pairwise_squared_dist(x, x)
    yy = _pairwise_squared_dist(y, y)
    xy = _pairwise_squared_dist(x, y)

    k_xx = torch.exp(-xx / (2 * rho * rho))
    k_yy = torch.exp(-yy / (2 * rho * rho))
    k_xy = torch.exp(-xy / (2 * rho * rho))

    return k_xx.mean() + k_yy.mean() - 2 * k_xy.mean()
