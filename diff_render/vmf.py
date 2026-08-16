import math
import torch

from .frame import Frame

def vmf_sample(mean_dir: torch.Tensor, kappa: float | torch.Tensor = 1000.0) -> torch.Tensor:
    """Sample directions from a 3D von Mises-Fisher distribution."""
    device = mean_dir.device
    dtype = mean_dir.dtype
    shape = mean_dir.shape[:-1]

    kappa = torch.as_tensor(kappa, device=device, dtype=dtype)

    # Sample cos(theta) from the inverse CDF.
    u1 = torch.rand(*shape, 1, device=device, dtype=dtype).clamp(min=1e-7)
    u2 = torch.rand(*shape, 1, device=device, dtype=dtype)

    exp_minus_2kappa = torch.exp(-2.0 * kappa)

    cos_theta = 1.0 + torch.log(
        u1 + (1.0 - u1) * exp_minus_2kappa
    ) / kappa
    cos_theta = cos_theta.clamp(-1.0, 1.0)

    sin_theta = torch.sqrt(torch.clamp(1.0 - cos_theta ** 2, min=0.0))
    phi = 2.0 * math.pi * u2

    # Direction in the local frame.
    local_dir = torch.cat([
        sin_theta * torch.cos(phi),
        sin_theta * torch.sin(phi),
        cos_theta,
    ], dim=-1)

    # Transform from the frame centered at mean_dir to world space.
    return Frame(mean_dir).to_world(local_dir)


def vmf_pdf(mean_dir: torch.Tensor, sample_dir: torch.Tensor, kappa: float | torch.Tensor = 1000.0) -> torch.Tensor:
    """Evaluate the 3D von Mises-Fisher PDF."""
    kappa = torch.as_tensor(kappa, device=mean_dir.device, dtype=mean_dir.dtype)
    cos_theta = (mean_dir * sample_dir).sum(dim=-1, keepdim=True)

    denom = -torch.expm1(-2.0 * kappa).clamp_min(1e-8)
    normalization = (
        kappa
        / (2.0 * math.pi * denom)
    )

    return normalization * torch.exp(
        kappa * (cos_theta - 1.0)
    )