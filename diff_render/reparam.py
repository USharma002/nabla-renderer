import torch
from tqdm.auto import tqdm

from .bsdf import hemisphere_correction
from .camera import Camera
from .path import PathTracer
from .ray import Ray
from .scene import Scene
from .utils import normalize
from .vmf import vmf_pdf, vmf_sample


def differentiable_rotation(w_a: torch.Tensor, w_b: torch.Tensor) -> torch.Tensor:
    # α = w_a * w_b, β = w_a × w_b
    α = (w_a * w_b).sum(dim=-1, keepdim=True)
    β = torch.linalg.cross(w_a, w_b, dim=-1)

    β_x, β_y, β_z = β[..., 0], β[..., 1], β[..., 2]
    zero = torch.zeros_like(β_x)

    # [β]_x is the skew-symmetric cross-product matrix of β
    skew = torch.stack([
        zero, -β_z, β_y,
        β_z, zero, -β_x,
        -β_y, β_x, zero,
    ], dim=-1).reshape(*β.shape[:-1], 3, 3)

    # β^T β is the outer product of β with itself
    β_outer = β.unsqueeze(-1) @ β.unsqueeze(-2)
    eye = torch.eye(3, device=w_a.device, dtype=w_a.dtype)

    # R = α I + [β]_x + β β^T / (1 + α)
    denom = (1.0 + α.unsqueeze(-1)).clamp_min(1e-7)
    R = α.unsqueeze(-1) * eye + skew + β_outer / denom
    return R


def tangent_plane_occluder(origin: torch.Tensor, p0: torch.Tensor, n0: torch.Tensor,
                            p1: torch.Tensor, n1: torch.Tensor) -> torch.Tensor:

    # p0 and p1 are the two candidate occluder points, with normals n0 and n1.
    d0 = normalize(p0 - origin)
    d1 = normalize(p1 - origin)

    # Compute the intersection of the two tangent planes defined by (p0, n0) and (p1, n1).
    denom0 = (d1 * n0).sum(dim=-1, keepdim=True)
    denom1 = (d0 * n1).sum(dim=-1, keepdim=True)

    eps = torch.finfo(p0.dtype).eps

    def safe_denom(d, eps):
        sign = torch.sign(d)
        sign = torch.where(sign == 0, torch.ones_like(sign), sign)
        return torch.where(d.abs() > eps, d, sign * eps)

    # Avoid division by zero by clamping the denominators to a small positive/negative value.
    denom0 = safe_denom(denom0, eps)
    denom1 = safe_denom(denom1, eps)

    # Compute the intersection points of the rays from the origin to p0 and p1 with the tangent planes.
    t0 = ((p0 - origin) * n0).sum(dim=-1, keepdim=True) / denom0
    t1 = ((p1 - origin) * n1).sum(dim=-1, keepdim=True) / denom1

    # Determine which point is occluded by the other, if any.
    p0_occludes_p1 = (t0 > 0.0) & (t0 <= (p1 - origin).norm(dim=-1, keepdim=True))
    p1_occludes_p0 = (t1 > 0.0) & (t1 <= (p0 - origin).norm(dim=-1, keepdim=True))

    # If neither point occludes the other, compute the intersection of the two tangent planes.
    line_dir = torch.linalg.cross(n0, n1, dim=-1)

    # Use 1e-3 because denom is proportional to the square of line_dir's norm (so denom > 1e-6 > eps)
    intersecting = line_dir.norm(dim=-1, keepdim=True) > 1e-3
    in_plane_dir = torch.linalg.cross(n0, line_dir, dim=-1)

    denom = (n1 * in_plane_dir).sum(dim=-1, keepdim=True)
    denom = safe_denom(denom, eps)
    p_edge = p0 + ((p1 - p0) * n1).sum(dim=-1, keepdim=True) / denom * in_plane_dir

    return torch.where(
        p0_occludes_p1,
        p0,
        torch.where(p1_occludes_p0, p1, torch.where(intersecting, p_edge, p0)),
    )


def select_occluder_direction(scene: Scene, origin: torch.Tensor, center_dir: torch.Tensor,
                               N: int = 4, k: float = 1000.0) -> torch.Tensor:

    center = center_dir.detach()

    # Sample N directions from the von Mises-Fisher distribution centered at center_dir
    probe_dirs = [center] + [vmf_sample(center, kappa=k) for _ in range(N - 1)]

    hit_t, hit_p, hit_n, hit_id, hit_valid = [], [], [], [], []

    for direction in probe_dirs:
        si = scene.intersect(Ray(origin, direction))
        valid = si.is_valid()
        hit_t.append(torch.where(valid, si.t.unsqueeze(-1), torch.full_like(si.t.unsqueeze(-1), float('inf'))).detach())

        # The reparameterization tracks material points, not the location at
        # which a fixed ray re-intersects the moved surface.
        hit_p.append(si.motion_p)
        hit_n.append(normalize(si.geometric_n))
        hit_id.append(torch.where(
            valid,
            si.shape.unsqueeze(-1),
            torch.full_like(si.shape.unsqueeze(-1), -1),
        ).detach())
        hit_valid.append(valid)

    t_stack = torch.stack(hit_t)
    p_stack = torch.stack(hit_p)
    n_stack = torch.stack(hit_n)
    id_stack = torch.stack(hit_id)
    valid_stack = torch.stack(hit_valid)
    has_occluder = valid_stack.any(dim=0)

    order = torch.argsort(t_stack, dim=0)
    p_sorted = torch.gather(p_stack, 0, order.expand_as(p_stack))
    n_sorted = torch.gather(n_stack, 0, order.expand_as(n_stack))
    id_sorted = torch.gather(id_stack, 0, order)
    t_sorted = torch.gather(t_stack, 0, order)
    p0, n0, id0 = p_sorted[0], n_sorted[0], id_sorted[0]

    # Determine the first occluder that is a different object than the closest hit.
    different_object = (id_sorted != id0) & (id_sorted != -1) & (id0 != -1)
    candidate_t = torch.where(different_object, t_sorted, torch.full_like(t_sorted, float('inf')))
    candidate = candidate_t.argmin(dim=0, keepdim=True)
    has_candidate = different_object.any(dim=0)

    p1 = torch.gather(p_sorted, 0, candidate.expand_as(p_sorted[:1])).squeeze(0)
    n1 = torch.gather(n_sorted, 0, candidate.expand_as(n_sorted[:1])).squeeze(0)

    # Compute the candidate occluder point on the tangent plane of the closest hit.
    candidate_point = tangent_plane_occluder(origin, p0, n0, p1, n1)
    point = torch.where(has_candidate, candidate_point, p0)
    direction = normalize(point - origin)

    return torch.where(has_occluder, direction, normalize(center_dir))


def build_local_rotation(scene: Scene, origin: torch.Tensor, center_dir: torch.Tensor,
                         N: int = 4, k: float = 1000.0) -> torch.Tensor:

    # Build R(ω, θ) as a differentiable rotation matrix that maps the center direction to the selected occluder direction.
    w_p = select_occluder_direction(scene, origin, center_dir, N, k)
    return differentiable_rotation(w_p.detach(), w_p)



class ReparamPathTracer(PathTracer):
    """Loubet et al.'s reparameterized path tracer without control variates."""

    def __init__(self, max_depth: int = 5, num_samples: int = 128, N: int = 4,
                 k: float = 1000.0, roughness_threshold: float = 0.15,
                 pixel_filter_sigma: float = 0.5):
        super().__init__(max_depth=max_depth, num_samples=num_samples)

        self.N = N
        self.k = k
        
        self.roughness_threshold = roughness_threshold
        self.pixel_filter_sigma = pixel_filter_sigma

    @staticmethod
    def reparameterize_direction(scene: Scene, origin: torch.Tensor, center_dir: torch.Tensor,
                                use_convolution: torch.Tensor, N: int, k: float):
        center = center_dir.detach()

        # Build rotation
        rotation = build_local_rotation(scene, origin, center_dir, N, k)

        # sample from vMF
        kernel_sample = vmf_sample(center, kappa=k)
        inner_dir = torch.where(use_convolution, kernel_sample, center)

        # rotate the sampled direction to align with the selected occluder direction
        transformed_dir = normalize((rotation @ inner_dir.unsqueeze(-1)).squeeze(-1))

        # Eq. (20).  At forward pass this has value one; its derivative accounts for
        # movement of the spherical-convolution kernel.
        cos_theta = (normalize(center_dir) * transformed_dir).sum(dim=-1, keepdim=True)
        kernel_weight = torch.exp(k * (cos_theta - cos_theta.detach()))
        kernel_weight = torch.where(use_convolution, kernel_weight, torch.ones_like(kernel_weight))

        return transformed_dir, kernel_weight

    
    def trace_path(self, scene: Scene, camera: Camera) -> torch.Tensor:
        primary_ray = camera.sample_gaussian(sigma=self.pixel_filter_sigma, truncation=4.0)

        base_filter_pdf = camera.gaussian_solid_angle_pdf(
            primary_ray.dirs, sigma=self.pixel_filter_sigma, truncation=4.0
        ).detach()

        no_convolution = torch.zeros_like(primary_ray.origins[..., :1], dtype=torch.bool)

        # Find the reparameterized direction and the associated kernel weight
        wi, _ = self.reparameterize_direction(scene, primary_ray.origins, primary_ray.dirs, no_convolution, self.N, self.k)

        # Compute the pixel-filter weight for the reparameterized direction. 
        transformed_filter_pdf = camera.gaussian_solid_angle_pdf(
            wi, sigma=self.pixel_filter_sigma, truncation=4.0
        )
        pixel_weight = transformed_filter_pdf / base_filter_pdf

        # Trace the reparameterized path
        ray = Ray(primary_ray.origins, wi)
        β = torch.ones_like(ray.origins) * pixel_weight
        L = torch.zeros_like(ray.origins)

        for _ in range(self.max_depth):
            si = scene.intersect(ray)

            # Direct emission from light sources
            Le = β * si.emission
            L = L + torch.where(si.is_valid(), Le, torch.zeros_like(L))

            wo = -ray.dirs

            # Eq. (15) uses p(ω_i, θ0): sample and PDF are frozen at θ₀, while f
            # is subsequently evaluated at the live transformed direction.
            rand_uv = torch.rand_like(wo[..., :2])
            bsdf_wi, _, bsdf_pdf = si.bsdf.sample(wo.detach(), si.n.detach(), rand_uv=rand_uv)
            bsdf_wi, bsdf_pdf = bsdf_wi.detach(), bsdf_pdf.detach()

            # Use the convolution for rough surfaces; si.bsdf.roughness selects
            # metallic roughness or 1.0 for diffuse/dielectric.
            use_convolution = (si.bsdf.roughness.unsqueeze(-1) >= self.roughness_threshold).detach()

            origins = si.spawn_ray(bsdf_wi).origins
            
            # Reparameterize the sampled direction and compute the kernel weight.
            wi, kernel_weight = self.reparameterize_direction(scene, origins, bsdf_wi, use_convolution, self.N, self.k)

            # Apply the hemisphere correction if using the convolution.
            correction = torch.where(
                use_convolution,
                hemisphere_correction(si.n, wi, self.k),
                torch.ones_like(kernel_weight),
            )

            f_s = si.bsdf.eval(wo, si.n, wi) / correction

            # For Dirac BSDFs, eval() is 0.0 and reparameterization is invalid.
            # We must use the exact (live) reflected/refracted direction and weight.
            live_wi, live_f_s, live_pdf = si.bsdf.sample(wo, si.n, rand_uv=rand_uv)
            
            wi = torch.where(si.bsdf.is_dirac, live_wi, wi)
            f_s = torch.where(si.bsdf.is_dirac, live_f_s, f_s)
            bsdf_pdf = torch.where(si.bsdf.is_dirac, live_pdf, bsdf_pdf)
            kernel_weight = torch.where(si.bsdf.is_dirac, torch.ones_like(kernel_weight), kernel_weight)

            # Update the path throughput and spawn the next ray.
            β = torch.where(
                si.is_valid() & (bsdf_pdf > 1e-6),
                β * f_s * kernel_weight / bsdf_pdf.clamp(min=1e-8),
                torch.zeros_like(β),
            )
            ray = si.spawn_ray(wi)


        return L

    def sample(self, scene: Scene, camera: Camera):
        accum_L = torch.zeros_like(camera.origins)
        for _ in tqdm(range(self.num_samples), desc="ReparamTracer"):
            accum_L += self.trace_path(scene, camera)

        return accum_L / self.num_samples

    def sample_jvp(self, scene_fn, tx_in: torch.Tensor, v_in: torch.Tensor, camera: Camera, seed: int = 42) -> torch.Tensor:
        """Computes per-pixel JVP (dI/dtheta * v) sample-by-sample for Reparam path tracer."""
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        accum_jvp = torch.zeros_like(camera.origins)

        for _ in tqdm(range(self.num_samples), desc="ReparamPathTracer (JVP)"):
            def trace_fn(t_val):
                sc = scene_fn(t_val)
                return self.trace_path(sc, camera)

            _, jvp_sample = torch.autograd.functional.jvp(trace_fn, (tx_in,), (v_in,))
            accum_jvp = accum_jvp + jvp_sample

        return accum_jvp / self.num_samples