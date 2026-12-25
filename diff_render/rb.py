import torch

from .camera import Camera
from .path import radiance
from .ray import Ray
from .scene import Scene


class RBPathTracer:
    """Radiative Backpropagation (Nimier-David et al. 2020), unbiased version."""

    def __init__(self, max_depth=5, num_samples=128):
        self.max_depth = max_depth
        self.num_samples = num_samples

    @torch.no_grad()
    def sample_path(self, scene: Scene, camera: Camera, seed: int = 42):
        """Render the image."""
        torch.manual_seed(seed)
        accum = torch.zeros_like(camera.origins)

        for _ in range(self.num_samples):
            accum += radiance(scene, camera.sample(), self.max_depth)

        return accum / self.num_samples

    def radiative_backprop(self, scene: Scene, camera: Camera, dL):
        """Emit the adjoint radiance dL from the camera and propagate it into the scene."""
        weight = dL.detach() / self.num_samples

        for _ in range(self.num_samples):
            ray = camera.sample()
            self.radiative_backprop_sample(scene, ray, weight)

    def radiative_backprop_sample(self, scene: Scene, ray: Ray, weight):
        for depth in range(self.max_depth):
            si = scene.intersect(ray)

            # Backpropagate through the emission
            Le = torch.where(si.is_valid(), si.emission, 0.0)
            if Le.requires_grad:
                (Le * weight).sum().backward()

            remaining_depth = self.max_depth - depth - 1
            if remaining_depth == 0:
                break

            # Sample BSDF to get new ray direction
            wi, bsdf_value, bsdf_pdf = si.bsdf.sample(-ray.dirs, si.n)
            bsdf_weight = si.path_weight(bsdf_value, bsdf_pdf)
            ray = si.spawn_ray(wi).detach()

            # Backpropagate through the BSDF
            if bsdf_weight.requires_grad:
                with torch.no_grad():
                    Li = radiance(scene, ray, remaining_depth)
                (bsdf_weight * Li * weight).sum().backward()

            weight = weight * bsdf_weight.detach()
