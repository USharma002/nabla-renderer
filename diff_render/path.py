import torch
from tqdm.auto import tqdm

from .camera import Camera
from .ray import Ray
from .scene import Scene


def radiance(scene: Scene, ray: Ray, max_depth: int):
    """Estimate the radiance arriving along each ray with one random path."""
    L = torch.zeros_like(ray.dirs)  # Accumulated radiance
    β = torch.ones_like(ray.dirs)   # Path throughput

    for _ in range(max_depth):
        si = scene.intersect(ray)

        # Direct emission from light sources
        Le = β * si.emission
        L = L + torch.where(si.is_valid(), Le, 0.0)

        # Sample BSDF to get new ray direction and update throughput
        wi, bsdf_value, bsdf_pdf = si.bsdf.sample(-ray.dirs, si.n)
        β = β * si.path_weight(bsdf_value, bsdf_pdf)

        # Update ray for next bounce
        ray = si.spawn_ray(wi)

    return L


class PathTracer:
    """Monte Carlo path tracer, differentiated with autodiff (AD)."""

    def __init__(self, max_depth=5, num_samples=128):
        self.max_depth = max_depth
        self.num_samples = num_samples

    def trace_path(self, scene: Scene, camera: Camera):
        """Render one sample per pixel."""
        ray = camera.sample()
        return radiance(scene, ray, self.max_depth)

    def sample(self, scene: Scene, camera: Camera):
        """Render the image."""
        accum = torch.zeros_like(camera.origins)

        for _ in tqdm(range(self.num_samples), desc=type(self).__name__):
            accum = accum + self.trace_path(scene, camera)

        return accum / self.num_samples

    def sample_jvp(self, scene_fn, θ, dθ, camera: Camera, seed: int = 42):
        """Render the gradient image dI/dθ · dθ, where scene_fn(θ) returns the scene."""
        torch.manual_seed(seed)
        accum = torch.zeros_like(camera.origins)

        def render(x):
            return self.trace_path(scene_fn(x), camera)

        for _ in tqdm(range(self.num_samples), desc=f"{type(self).__name__} (JVP)"):
            _, jvp = torch.autograd.functional.jvp(render, θ, dθ)
            accum += jvp

        return accum / self.num_samples
