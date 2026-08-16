import torch
from tqdm.auto import tqdm
from .scene import Scene
from .camera import Camera
from .ray import Ray


class PathTracer:
    """Monte Carlo path tracer."""
    
    def __init__(self, max_depth=5, num_samples=128):
        self.max_depth = max_depth
        self.num_samples = num_samples

    def sample(self, scene: Scene, camera: Camera):
        """Render via path tracing."""
        accum_L = torch.zeros_like(camera.origins)

        for _ in tqdm(range(self.num_samples), desc="PathTracer"):
            ray = camera.sample()
            β = torch.ones_like(ray.origins) # Path throughput
            L = torch.zeros_like(ray.origins) # Accumulated radiance

            for depth in range(self.max_depth):
                si = scene.intersect(ray)

                # Direct emission from light sources
                Le = β * si.emission
                L = L + torch.where(si.is_valid(), Le, 0.0)

                # Sample BSDF to get new ray direction and update throughput
                bsdf_wi, bsdf_value, bsdf_pdf = si.bsdf.sample(-ray.dirs, si.n)

                # Update ray for next bounce
                ray = si.spawn_ray(bsdf_wi)
                safe_pdf = torch.clamp(bsdf_pdf, min=1e-8)
                valid_bounce = si.is_valid() & (bsdf_pdf > 1e-8)
                β = torch.where(valid_bounce, β * bsdf_value / safe_pdf, 0.0)

            accum_L += L

        return accum_L / self.num_samples