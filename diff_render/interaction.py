from dataclasses import dataclass

import torch

from .bsdf import BSDF
from .ray import Ray
from .utils import dot


@dataclass
class SurfaceInteraction:
    """What each ray hit. The fields are meaningless for rays that missed."""

    valid: torch.Tensor        # (..., 1) whether the ray hit anything
    t: torch.Tensor            # (..., 1) distance along the ray
    p: torch.Tensor            # (..., 3) hit point
    motion_p: torch.Tensor     # (..., 3) hit point that moves along with the surface
    n: torch.Tensor            # (..., 3) shading normal
    geometric_n: torch.Tensor  # (..., 3) triangle normal
    barycentric: torch.Tensor  # (..., 3)
    triangle: torch.Tensor     # (...)    triangle index
    mesh: torch.Tensor         # (..., 1) mesh index
    emission: torch.Tensor     # (..., 3)
    bsdf: BSDF

    def is_valid(self) -> torch.Tensor:
        return self.valid

    def path_weight(self, f, pdf) -> torch.Tensor:
        """Throughput factor f / pdf, or 0 where the path ends."""
        alive = self.valid & (pdf > 1e-8)
        return torch.where(alive, f / pdf.clamp(min=1e-8), 0.0)

    def spawn_ray(self, direction: torch.Tensor, eps: float = 1e-3) -> Ray:
        """Ray that leaves the surface, with a small offset to avoid hitting it again."""
        side = torch.where(dot(direction, self.geometric_n) >= 0.0, 1.0, -1.0)
        origin = self.p + eps * side * self.geometric_n
        return Ray(origin, direction)
