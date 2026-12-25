import torch

from .camera import Camera
from .path import radiance
from .scene import Scene


def relative_grad(x):
    """Returns 1 with the gradient dx / x, or 0 where x is zero."""
    x_detached = x.detach()
    nonzero = x_detached != 0.0
    denom = torch.where(nonzero, x_detached, 1.0)
    return torch.where(nonzero, x / denom, 0.0)


class PRBPathTracer:
    """Path Replay Backpropagation (Vicini et al. 2021)."""

    def __init__(self, max_depth=5, num_samples=128):
        self.max_depth = max_depth
        self.num_samples = num_samples

        self.seed = 42
        self._primal_samples = []

    @torch.no_grad()
    def sample_path(self, scene: Scene, camera: Camera, seed: int = 42):
        """Render the image and store the radiance of every path."""
        self.seed = seed
        torch.manual_seed(seed)

        self._primal_samples.clear()
        accum = torch.zeros_like(camera.origins)

        for _ in range(self.num_samples):
            L = radiance(scene, camera.sample(), self.max_depth)
            self._primal_samples.append(L)
            accum += L

        return accum / self.num_samples

    def sample_adjoint(self, scene: Scene, camera: Camera, _primal_img, dL):
        """Replay the same paths and backpropagate dL at every bounce."""
        # Same random numbers -> same paths
        torch.manual_seed(self.seed)
        scale = dL.detach() / self.num_samples

        for L in self._primal_samples:
            ray = camera.sample()
            β = torch.ones_like(L)

            for _ in range(self.max_depth):
                si = scene.intersect(ray)

                # Direct emission from light sources
                Le = torch.where(si.is_valid(), β * si.emission, 0.0)

                # Radiance arriving from the remaining bounces
                L = L - Le.detach()

                wi, bsdf_value, bsdf_pdf = si.bsdf.sample(-ray.dirs, si.n)

                # Backpropagate through the emission and the BSDF
                Lo = Le + torch.where(si.is_valid(), L * relative_grad(bsdf_value), 0.0)
                if Lo.requires_grad:
                    (scale * Lo).sum().backward()

                # Update throughput and ray for next bounce (detached)
                β = β * si.path_weight(bsdf_value, bsdf_pdf).detach()
                ray = si.spawn_ray(wi).detach()
