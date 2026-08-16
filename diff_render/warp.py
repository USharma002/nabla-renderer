import math

import torch
from tqdm.auto import tqdm

from .camera import Camera
from .path import PathTracer
from .ray import Ray
from .scene import Scene
from .utils import normalize
from .vmf import vmf_sample


def boundary_test(normal: torch.Tensor, ray_dir: torch.Tensor,
                  beta: float = 0.01) -> torch.Tensor:
    # Nonlinear vertex boundary test from Bangaru et al. Appendix A.
    cosine_sq = (normal * ray_dir).sum(dim=-1, keepdim=True).square()
    return cosine_sq / (1.0 - (1.0 - beta) * (1.0 - cosine_sq))


def mesh_boundary_test(scene: Scene, si, ray_dir: torch.Tensor,
                       beta: float = 0.01) -> torch.Tensor:
    # Gathers per-vertex boundary values and blends them over the triangle
    prim_index = si.prim_index
    mesh = scene._mesh

    vertex_normals = mesh.boundary_vertex_normals(prim_index.clamp(min=0))
    
    values = boundary_test(vertex_normals, ray_dir.unsqueeze(-2), beta)
    values = torch.where(
        mesh.silhouette_vertices(prim_index, ray_dir).unsqueeze(-1),
        torch.zeros_like(values),
        values,
    )
    values = (si.uv.unsqueeze(-1) * values).sum(dim=-2)
    
    return torch.where(si.is_valid(), values, torch.ones_like(values))


def direct_warp(si, direction: torch.Tensor,
                origin: torch.Tensor | None = None) -> torch.Tensor:
    # Direct warp from relative surface motion (Eq. 6) following the Errata.
    # The Errata specifies treating the numerator and denominator as matrices

    relative_position = si.motion_p if origin is None else si.motion_p - origin
    relative_motion = relative_position - relative_position.detach()
    tiny = torch.finfo(si.t.dtype).tiny
    
    # Project relative_motion onto the tangent space of direction (omega)
    # V = (1 / t) * (relative_motion - direction * dot(direction, relative_motion))
    dot_product = (direction * relative_motion).sum(dim=-1, keepdim=True)
    projected_motion = relative_motion - direction * dot_product
    
    return projected_motion / si.t.unsqueeze(-1).clamp_min(tiny)


def _normalized_warp(weights: torch.Tensor, dweights: torch.Tensor,
                     direct_warps: torch.Tensor):
    # Normalized warp estimator from Algorithm 2.
    z = weights.sum(dim=0, keepdim=True)
    dz = dweights.sum(dim=0, keepdim=True)
    
    weighted_v = (weights * direct_warps).sum(dim=0, keepdim=True)
    warp = weighted_v / z
    
    divergence = (
        (dweights * direct_warps).sum(dim=-1, keepdim=True).sum(dim=0, keepdim=True) / z
        - (weighted_v * dz).sum(dim=-1, keepdim=True) / z.square()
    )
    
    return warp.squeeze(0), divergence.squeeze(0)


def _geometric_count(probability: float, device: torch.device) -> int:
    # Sample N >= 1 from the geometric distribution.
    if probability == 1.0:
        return 1

    u = torch.rand((), device=device).item()
    return int(math.floor(math.log1p(-u) / math.log1p(-probability))) + 1


def _spherical_probe_stacks(scene: Scene, origin: torch.Tensor,
                             center_dir: torch.Tensor, num_probes: int,
                             kappa: float, beta: float):
    # Builds the weight, d-weight, and direct-warp stacks using vMF sampling.
    # Fully vectorized to avoid loops and explicit stacks/unstacks.
    center = normalize(center_dir.detach())
    kappa_t = torch.as_tensor(kappa, device=origin.device, dtype=origin.dtype)
    vmf_norm = kappa_t / (2.0 * torch.pi * (-torch.expm1(-2.0 * kappa_t)))

    expanded_center = center.unsqueeze(0).expand(num_probes, *([-1] * center.ndim))
    expanded_origin = origin.unsqueeze(0).expand(num_probes, *([-1] * origin.ndim))

    direction = vmf_sample(expanded_center, kappa=kappa_t)
    si = scene.intersect(Ray(expanded_origin.detach(), direction))

    boundary = mesh_boundary_test(scene, si, direction, beta)

    exponent = kappa_t * (1.0 - (expanded_center * direction).sum(dim=-1, keepdim=True))
    exp_distance = torch.exp(exponent)
    denominator = exp_distance - 1.0 + boundary
    pdf = vmf_norm / exp_distance

    weights = 1.0 / (denominator * pdf)
    tangent_direction = direction - expanded_center * (expanded_center * direction).sum(dim=-1, keepdim=True)

    dweights = (
        kappa_t * exp_distance * tangent_direction /
        (denominator.square() * pdf)
    )

    direct = direct_warp(si, direction, expanded_origin)
    direct_warps = torch.where(si.is_valid(), direct, torch.zeros_like(direct))

    return weights, dweights, direct_warps


def estimate_warp_consistent(scene: Scene, origin: torch.Tensor,
                              center_dir: torch.Tensor, num_probes: int = 8,
                              kappa: float = 1e4, beta: float = 0.01):
    # Consistent (biased) warp estimator from Algorithm 2.
    warp, divergence = _normalized_warp(
        *_spherical_probe_stacks(scene, origin, center_dir, num_probes, kappa, beta)
    )
    return warp - warp.detach(), divergence - divergence.detach()


def estimate_warp_unbiased(scene: Scene, origin: torch.Tensor,
                           center_dir: torch.Tensor,
                           rr_probability: float = 1.0 / 8.0,
                           kappa: float = 1e4, beta: float = 0.01):
    # Unbiased warp estimator using Russian-roulette termination (Algorithm 3).

    count = _geometric_count(rr_probability, origin.device)
    weights, dweights, direct_warps = _spherical_probe_stacks(
        scene, origin, center_dir, count, kappa, beta
    )

    z = torch.cumsum(weights, dim=0)
    dz = torch.cumsum(dweights, dim=0)
    
    inv_z = 1.0 / z
    dZ_div_Z_sq = dz / z.square()
    
    previous_inv_z = torch.cat([torch.zeros_like(inv_z[:1]), inv_z[:-1]], dim=0)
    previous_dZ_div_Z_sq = torch.cat([torch.zeros_like(dZ_div_Z_sq[:1]), dZ_div_Z_sq[:-1]], dim=0)
    
    # T_i estimates 1/Z_infty.
    T_i = inv_z - previous_inv_z

    dT_i = -dZ_div_Z_sq + previous_dZ_div_Z_sq
    
    i_indices = torch.arange(count, device=weights.device, dtype=weights.dtype)
    survival = (1.0 - rr_probability) ** i_indices
    survival = survival.view(-1, *([1] * (weights.ndim - 1)))
    
    inv_z_hat = (T_i / survival).sum(dim=0)
    grad_inv_z_hat = (dT_i / survival).sum(dim=0)

    weighted_v = (weights * direct_warps).sum(dim=0)
    
    # The true unbiased estimator for the warp must use the RR-estimated 1/Z (inv_z_hat).
    warp = weighted_v * inv_z_hat
    
    # By the product rule: d(U * V) = dU * V + U * dV.
    divergence = (
        (dweights * direct_warps).sum(dim=-1, keepdim=True).sum(dim=0) * inv_z_hat
        + (weights * (direct_warps * grad_inv_z_hat).sum(dim=-1, keepdim=True)).sum(dim=0)
    )
    
    return warp - warp.detach(), divergence - divergence.detach()


def estimate_warp(scene: Scene, origin: torch.Tensor, center_dir: torch.Tensor,
                  num_probes: int = 8, kappa: float = 1e4, beta: float = 0.01,
                  unbiased: bool = False, rr_probability: float = 1.0 / 8.0):
    if unbiased:
        return estimate_warp_unbiased(scene, origin, center_dir, rr_probability, kappa, beta)
    return estimate_warp_consistent(scene, origin, center_dir, num_probes, kappa, beta)


def trace_warp_path(scene: Scene, camera: Camera, *, max_depth: int,
                    num_probes: int, kappa: float, beta: float,
                    pixel_filter_sigma: float, unbiased: bool,
                    rr_probability: float) -> torch.Tensor:
    # Primary sample through the pixel reconstruction filter
    primary_ray = camera.sample_gaussian(sigma=pixel_filter_sigma, truncation=4.0)

    primary_warp, primary_divergence = estimate_warp(
        scene, primary_ray.origins, primary_ray.dirs,
        num_probes, kappa, beta, unbiased, rr_probability,
    )
    ray = Ray(primary_ray.origins, normalize(primary_ray.dirs + primary_warp))

    β = torch.ones_like(ray.origins) * (1.0 + primary_divergence)
    L = torch.zeros_like(ray.origins)

    for _ in range(max_depth):
        si = scene.intersect(ray)

        # Direct emission from light sources
        Le = β * si.emission
        L = L + torch.where(si.is_valid(), Le, torch.zeros_like(L))

        wo = -ray.dirs

        bsdf_wi, bsdf_value, bsdf_pdf = si.bsdf.sample(wo.detach(), si.n.detach())
        bsdf_wi, bsdf_pdf = bsdf_wi.detach(), bsdf_pdf.detach()

        origins = si.spawn_ray(bsdf_wi).origins
        warp, divergence = estimate_warp(
            scene, origins, bsdf_wi,
            num_probes, kappa, beta, unbiased, rr_probability,
        )

        warped_wi = normalize(bsdf_wi + warp)
        f_s = si.bsdf.eval(wo, si.n, warped_wi)

        # For Dirac BSDFs, eval() is 0.0; use exact sample direction and live weight
        warped_wi = torch.where(si.bsdf.is_dirac, bsdf_wi, warped_wi)
        f_s = torch.where(si.bsdf.is_dirac, bsdf_value, f_s)
        divergence = torch.where(si.bsdf.is_dirac, torch.zeros_like(divergence), divergence)

        # Update the path throughput and spawn the next ray.
        β = torch.where(
            si.is_valid() & (bsdf_pdf > 0.0),
            β * f_s * (1.0 + divergence) / bsdf_pdf,
            torch.zeros_like(β),
        )
        ray = si.spawn_ray(warped_wi)

    return L


class WarpPathTracer(PathTracer):
    # Warped-area path tracer using Bangaru et al. (2020)
    def __init__(self, max_depth: int = 5, num_samples: int = 128,
                 num_probes: int = 8, kappa: float = 1e4,
                 beta: float = 0.01, pixel_filter_sigma: float = 0.5,
                 unbiased: bool = False, rr_probability: float = 1.0 / 8.0):
        super().__init__(max_depth=max_depth, num_samples=num_samples)

        self.num_probes = num_probes
        self.kappa = kappa
        self.beta = beta

        self.pixel_filter_sigma = pixel_filter_sigma
        self.unbiased = unbiased
        self.rr_probability = rr_probability

    def trace_path(self, scene: Scene, camera: Camera) -> torch.Tensor:
        return trace_warp_path(
            scene, camera,
            max_depth=self.max_depth,
            num_probes=self.num_probes,
            kappa=self.kappa,
            beta=self.beta,
            pixel_filter_sigma=self.pixel_filter_sigma,
            unbiased=self.unbiased,
            rr_probability=self.rr_probability,
        )

    def sample(self, scene: Scene, camera: Camera):
        accum_L = torch.zeros_like(camera.origins)
        for _ in tqdm(range(self.num_samples), desc="WarpPathTracer"):
            accum_L = accum_L + self.trace_path(scene, camera)
        return accum_L / self.num_samples

    def sample_jvp(self, scene_fn, tx_in: torch.Tensor, v_in: torch.Tensor, camera: Camera, seed: int = 42) -> torch.Tensor:
        """Computes per-pixel JVP (dI/dtheta * v) sample-by-sample for Warp path tracer."""
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        accum_jvp = torch.zeros_like(camera.origins)

        for _ in tqdm(range(self.num_samples), desc="WarpPathTracer (JVP)"):
            def trace_fn(t_val):
                sc = scene_fn(t_val)
                return self.trace_path(sc, camera)

            _, jvp_sample = torch.autograd.functional.jvp(trace_fn, (tx_in,), (v_in,))
            accum_jvp = accum_jvp + jvp_sample

        return accum_jvp / self.num_samples
