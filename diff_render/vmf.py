import math

import torch

from .frame import Frame


def vmf_sample(mean_dir: torch.Tensor, kappa: float) -> torch.Tensor:
    """Sample directions from a von Mises-Fisher distribution around mean_dir."""
    u1 = torch.rand_like(mean_dir[..., :1]).clamp(min=1e-7)
    u2 = torch.rand_like(mean_dir[..., :1])

    # Invert the CDF of cos(theta)
    cos_theta = 1.0 + torch.log(u1 + (1.0 - u1) * math.exp(-2.0 * kappa)) / kappa
    cos_theta = cos_theta.clamp(-1.0, 1.0)
    sin_theta = torch.sqrt(1.0 - cos_theta ** 2)
    phi = 2.0 * math.pi * u2

    x = sin_theta * torch.cos(phi)
    y = sin_theta * torch.sin(phi)
    local_dir = torch.cat((x, y, cos_theta), dim=-1)

    return Frame(mean_dir).to_world(local_dir)


def vmf_normalization(kappa: float) -> float:
    """Constant c of the density c * exp(kappa * (cos_theta - 1))."""
    return kappa / (2.0 * math.pi * -math.expm1(-2.0 * kappa))
