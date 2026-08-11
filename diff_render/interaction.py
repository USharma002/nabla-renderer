from .frame import Frame

import torch
from .ray import Ray

class SurfaceInteraction:
    """Surface intersection data."""
    
    def __init__(self, t: torch.Tensor, p: torch.Tensor, n: torch.Tensor, 
                 emission: torch.Tensor = None, bsdf=None,
                 motion_pos: torch.Tensor = None, shape: torch.Tensor = None,
                 prim_index: torch.Tensor = None, uv: torch.Tensor = None,
                 geometric_normal: torch.Tensor = None):
        
        self.t = t                  # distance along the ray to the intersection point
        self.n = n                  # surface normal at the intersection point                    
        self.p = p                  # intersection point in world coordinates
        self.bsdf = bsdf            # bsdf of t
        self.sh_frame = Frame(n)    # shading frame based on the surface normal

        self.uv = uv
        self.geometric_n = geometric_normal if geometric_normal is not None else n

        self.emission = emission if emission is not None else torch.zeros_like(p)
        self.motion_p = motion_pos if motion_pos is not None else p
        
        self.shape = shape if shape is not None else torch.full_like(t, -1, dtype=torch.long)
        self.prim_index = prim_index if prim_index is not None else torch.full_like(t, -1, dtype=torch.long)

    def is_valid(self) -> torch.Tensor:
        """Check if intersection is within valid range."""
        return ((self.t < 1e5) & (self.t > 0)).unsqueeze(-1)

    def oriented_n(self, ray_dir: torch.Tensor) -> torch.Tensor:
        """Return the shading normal oriented to face the incoming ray.

        Flips ``self.n`` when the ray and normal point in the same hemisphere
        (i.e. the ray is hitting the back face of the surface), matching the
        Mitsuba convention used before evaluating any BSDF.
        """
        return torch.where((self.n * ray_dir).sum(-1, keepdim=True) > 0.0, -self.n, self.n)

    def spawn_ray(self, direction: torch.Tensor, eps: float = 1e-3) -> "Ray":
        """Spawn a new ray from the surface, offset along the geometric normal."""
        origin = self.p + eps * self.geometric_n
        return Ray(origin, direction)