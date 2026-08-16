import torch
from .scene import Scene
from .camera import Camera
from .ray import Ray

def L_i(scene: Scene, x, wi, max_depth):
    """Estimate incoming radiance without building an autograd graph."""
    with torch.no_grad():
        L = torch.zeros_like(x)
        β = torch.ones_like(x)

        ray = Ray(x, wi)

        for _ in range(max_depth):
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
        return L

# This only implements the unbiased version, which is O(D^2)
# Modification is trivial for O(D) biased I version, but not implemented here.
class RBPathTracer:
    """Radiative Backpropagation (Nimier-David et al. 2020)."""

    def __init__(self, max_depth=5, num_samples=128):
        self.max_depth = max_depth
        self.num_samples = num_samples

    def sample_path(self, scene: Scene, camera: Camera, seed: int = 42):
        """Primal render, independent of the adjoint pass."""
        torch.manual_seed(seed)
        accum = torch.zeros_like(camera.origins)

        for _ in range(self.num_samples):
            rays = camera.sample()
            # Compute the incoming radiance at the sensor without building an autograd graph
            accum += L_i(scene, rays.origins, rays.dirs, self.max_depth)

        return accum / self.num_samples

    def radiative_backprop_sample(self, scene: Scene, x, wo, weight):
        """radiative_backprop_sample(π, x, ω_o, weight), unrolled over max_depth bounces."""
        weight = weight.detach()
        ray = Ray(x, wo)

        for depth in range(self.max_depth):
            si = scene.intersect(ray)

            # Direct emission from light sources
            Le = torch.where(si.is_valid(), si.emission, 0.0)

            # if emittance needs optimizaiton, then add gradient to the graph
            if Le.requires_grad:
                (Le * weight).sum().backward()

            if depth + 1 == self.max_depth:
                break

            wo = -ray.dirs.detach()
            wi, bsdf_value, bsdf_pdf = si.bsdf.sample(-ray.dirs.detach(), si.n.detach())

            # Detached copies of the sampled direction and PDF are used to compute the adjoint contribution
            β = si.bsdf.eval(wo, si.n, wi.detach())
            β = torch.where(si.bsdf.is_dirac, bsdf_value, β)
            ray = si.spawn_ray(wi.detach())

            # Compute the incoming radiance at the next bounce without building an autograd graph
            # This is the unbiased version with (D - i - 1) bounces for each estimate making it O(D^2)
            # Setting this to 1 would give a biased O(D) estimate
            Li = L_i(scene, ray.origins.detach(), wi.detach(), self.max_depth - depth - 1)

            adjoint = torch.where(si.is_valid(), weight * Li / bsdf_pdf.detach(), 0.0)

            # if bsdf needs optimization, then β.grad += backward(β)
            if β.requires_grad:
                (β * adjoint.detach()).sum().backward()

            with torch.no_grad():
                safe_pdf = torch.clamp(bsdf_pdf, min=1e-8)
                valid_bounce = si.is_valid() & (bsdf_pdf > 1e-8)
                weight = torch.where(valid_bounce, weight * bsdf_value / safe_pdf, 0.0)
                ray = si.spawn_ray(wi)

    def radiative_backprop(self, scene: Scene, camera: Camera, dL):
        """radiative_backprop(π, δ_y): seed each sensor ray with weight = δ_y / num_samples."""

        for _ in range(self.num_samples):
            rays = camera.sample()
            weight = dL / self.num_samples # Adjoint weight for each ray, scaled by the number of samples
            self.radiative_backprop_sample(scene, rays.origins, rays.dirs, weight)