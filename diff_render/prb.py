import torch
from .scene import Scene
from .camera import Camera
from .ray import Ray


def relative_grad(x, eps=1e-10):
    x_d = x.detach()
    safe = x_d.abs() > eps
    denom = torch.where(safe, x_d, torch.ones_like(x_d))
    return torch.where(safe, x / denom, torch.zeros_like(x))


class PRBPathTracer:
    def __init__(self, max_depth=5, num_samples=128):
        self.max_depth = max_depth
        self.num_samples = num_samples

        self.seed = 42
        self._primal_samples = []

    def sample_path(self, scene: Scene, camera: Camera, seed: int = 42):
        self.seed = seed
        torch.manual_seed(seed)

        self._primal_samples.clear()
        accum = torch.zeros_like(camera.origins)

        with torch.no_grad():
            for _ in range(self.num_samples):
                ray = camera.sample()

                L = torch.zeros_like(ray.origins)
                β = torch.ones_like(ray.origins)

                for _ in range(self.max_depth):
                    si = scene.intersect(ray)

                    # Direct emission from light sources
                    Le =  β * si.emission

                    L += torch.where(si.is_valid(), Le, 0.0)

                    # Sample BSDF to get new ray direction and update throughput
                    wi, bsdf_value, bsdf_pdf = si.bsdf.sample(-ray.dirs, si.n)
                    β = torch.where(si.is_valid() & (bsdf_pdf > 1e-8), β * bsdf_value / torch.clamp(bsdf_pdf, min=1e-8), 0.0)
                    
                    # Update ray for next bounce
                    ray = si.spawn_ray(wi)

                self._primal_samples.append(L)
                accum += L

        return accum / self.num_samples

    def sample_adjoint(self, scene: Scene, camera: Camera, _primal_img, dL):
        torch.manual_seed(self.seed)

        scale = dL / self.num_samples

        for sample_idx in range(self.num_samples):

            # Detached primal sample, so that the backward pass does not build a graph through the primal path.
            ray = camera.sample()
            ray = Ray(ray.origins.detach(), ray.dirs.detach())

            L = self._primal_samples[sample_idx]
            β = torch.ones_like(ray.origins)

            for _ in range(self.max_depth):
                si = scene.intersect(ray)

                # Direct emission from light sources
                Le = β.detach() * si.emission
                Le = torch.where(si.is_valid(), Le, torch.zeros_like(Le))

                # Incoming radiance at this bounce, suffix radiance (R_k)
                L = L - Le.detach()

                # same random stream -> identical (wi, w)
                wi, bsdf_value, bsdf_pdf = si.bsdf.sample(-ray.dirs, si.n)

                # differentiable f_s re-evaluation
                wo = -ray.dirs
                f_s = si.bsdf.eval(wo.detach(), si.n, wi.detach())
                f_s = torch.where(si.bsdf.is_dirac, bsdf_value, f_s)

                Lo = Le + torch.where(si.is_valid(), L * relative_grad(f_s), 0.0)
                if Lo.requires_grad:
                    (scale.detach() * Lo).sum().backward()

                # advance (fully detached)
                with torch.no_grad():
                    β = torch.where(si.is_valid() & (bsdf_pdf > 1e-8), β * bsdf_value / torch.clamp(bsdf_pdf, min=1e-8),
                                             torch.zeros_like(β))
                    ray = si.spawn_ray(wi.detach())