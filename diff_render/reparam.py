import functools
import math

import numpy as np
import torch

from .camera import Camera
from .path import PathTracer
from .ray import Ray
from .scene import Scene
from .utils import dot, normalize
from .vmf import vmf_normalization, vmf_sample


def differentiable_rotation(w_a: torch.Tensor, w_b: torch.Tensor) -> torch.Tensor:
    """Rotation matrix that takes direction w_a to w_b."""
    α = dot(w_a, w_b)[..., None]
    β = torch.linalg.cross(w_a, w_b)

    # Cross product matrix [β]_x
    x, y, z = β.unbind(dim=-1)
    zero = torch.zeros_like(x)
    row_x = torch.stack((zero, -z, y), dim=-1)
    row_y = torch.stack((z, zero, -x), dim=-1)
    row_z = torch.stack((-y, x, zero), dim=-1)
    cross = torch.stack((row_x, row_y, row_z), dim=-2)

    # R = α I + [β]_x + β β^T / (1 + α)
    identity = torch.eye(3, device=w_a.device)
    outer = β[..., :, None] * β[..., None, :]
    return α * identity + cross + outer / (1.0 + α).clamp(min=1e-7)


def avoid_zero(x, eps=1e-7):
    small = torch.where(x < 0.0, -eps, eps)
    return torch.where(x.abs() > eps, x, small)


def occludes(origin, p, n, other):
    """Whether the tangent plane at p hides the other point from the origin."""
    to_other = other - origin
    distance = to_other.norm(dim=-1, keepdim=True)

    t = dot(p - origin, n) / avoid_zero(dot(normalize(to_other), n))
    return (t > 0.0) & (t <= distance)


def silhouette_point(origin, p0, n0, p1, n1):
    """Estimate a point on the silhouette between two surfaces."""
    # Intersection line of the two tangent planes
    line = torch.linalg.cross(n0, n1)
    is_parallel = line.norm(dim=-1, keepdim=True) <= 1e-3

    # Move from p0 to that line, within the plane of p0
    step = torch.linalg.cross(n0, line)
    distance = dot(p1 - p0, n1) / avoid_zero(dot(n1, step))
    edge = torch.where(is_parallel, p0, p0 + distance * step)

    # Use the surface in front, or the edge if neither occludes the other
    point = torch.where(occludes(origin, p1, n1, p0), p1, edge)
    return torch.where(occludes(origin, p0, n0, p1), p0, point)


def select_probe(values, index):
    """Pick one probe for each pixel."""
    index = index.expand(1, *values.shape[1:])
    return values.gather(0, index)[0]


def build_local_rotation(scene: Scene, ray: Ray, num_probes: int, kappa: float) -> torch.Tensor:
    """Rotation that follows the silhouette near a ray. Its value is the identity."""
    # Trace the ray itself and a few probes around it
    center = ray.dirs.detach().expand(num_probes, *ray.dirs.shape)
    probes = vmf_sample(center[1:], kappa)
    dirs = torch.cat((center[:1], probes))
    origins = ray.origins.expand_as(dirs)

    si = scene.intersect(Ray(origins, dirs))
    t = torch.where(si.is_valid(), si.t.detach(), torch.inf)
    has_hit = t.amin(dim=0).isfinite()

    # Closest hit
    first = t.argmin(dim=0, keepdim=True)
    p0 = select_probe(si.motion_p, first)
    n0 = select_probe(si.geometric_n, first)

    # Closest hit on another mesh
    same_mesh = si.mesh == select_probe(si.mesh, first)
    t_other = torch.where(same_mesh, torch.inf, t)
    has_other = t_other.amin(dim=0).isfinite()

    second = t_other.argmin(dim=0, keepdim=True)
    p1 = select_probe(si.motion_p, second)
    n1 = select_probe(si.geometric_n, second)

    # Follow the silhouette, or the surface if there is only one
    silhouette = silhouette_point(ray.origins, p0, n0, p1, n1)
    point = torch.where(has_other, silhouette, p0)
    direction = torch.where(has_hit, normalize(point - ray.origins), center[0])

    return differentiable_rotation(direction.detach(), direction)


@functools.cache
def hemisphere_table(kappa: float, size: int = 4097, order: int = 128) -> torch.Tensor:
    """Fraction of a vMF lobe above the horizon, for cos(theta) from -1 to 1."""
    # Gauss-Legendre quadrature over the height z in [0, 1]
    nodes, weights = np.polynomial.legendre.leggauss(order)
    z = torch.from_numpy((nodes + 1.0) / 2.0)
    weights = torch.from_numpy(weights / 2.0)

    cos_theta = torch.linspace(-1.0, 1.0, size, dtype=torch.float64)[:, None]
    sin_theta = torch.sqrt(1.0 - cos_theta ** 2)

    # The integral over the azimuth is a Bessel function
    bessel_arg = kappa * sin_theta * torch.sqrt(1.0 - z ** 2)
    exponent = kappa * (cos_theta * z - 1.0) + bessel_arg
    integrand = torch.exp(exponent) * torch.special.i0e(bessel_arg)

    integral = (integrand * weights).sum(dim=-1)
    return 2.0 * math.pi * vmf_normalization(kappa) * integral


def hemisphere_correction(n: torch.Tensor, direction: torch.Tensor, kappa: float) -> torch.Tensor:
    """Compensate for the part of the vMF lobe below the horizon."""
    table = hemisphere_table(kappa).to(n)

    # Linear interpolation in the table
    cos_theta = dot(n, direction).clamp(-1.0, 1.0)
    position = (cos_theta + 1.0) / 2.0 * (len(table) - 1)
    lower = position.detach().long().clamp(max=len(table) - 2)
    correction = torch.lerp(table[lower], table[lower + 1], position - lower)

    # Values below 0.5 only occur below the horizon, where the BSDF is 0
    return correction.clamp(0.5, 1.0)


class ReparamPathTracer(PathTracer):
    """Reparameterized path tracer (Loubet et al. 2019), without control variates."""

    def __init__(self, max_depth=5, num_samples=128, num_probes=4, kappa=1000.0,
                 roughness_threshold=0.15, pixel_filter_sigma=0.5):
        super().__init__(max_depth, num_samples)
        self.num_probes = num_probes
        self.kappa = kappa
        self.roughness_threshold = roughness_threshold
        self.pixel_filter_sigma = pixel_filter_sigma

    def rotate(self, scene, ray, direction):
        """Rotate a direction along with the silhouettes near the ray."""
        R = build_local_rotation(scene, ray, self.num_probes, self.kappa)
        rotated = (R @ direction[..., None])[..., 0]
        return normalize(rotated)

    def sample_bsdf(self, scene, ray, si):
        """Sample the BSDF and reparameterize the sampled direction."""
        wo = -ray.dirs
        wi, bsdf_value, bsdf_pdf = si.bsdf.sample(wo, si.n)

        # Convolve rough BSDFs with a vMF kernel
        is_rough = si.bsdf.roughness.detach() >= self.roughness_threshold
        center = wi.detach()
        convolved_wi = torch.where(is_rough, vmf_sample(center, self.kappa), center)
        rotated_wi = self.rotate(scene, si.spawn_ray(wi), convolved_wi)

        # Derivative of the kernel, Eq. (20)
        cos_theta = dot(center, rotated_wi)
        kernel = torch.exp(self.kappa * (cos_theta - cos_theta.detach()))
        kernel = kernel / hemisphere_correction(si.n, rotated_wi, self.kappa)
        kernel = torch.where(is_rough, kernel, 1.0)

        rotated_value = si.bsdf.eval(wo, si.n, rotated_wi) * kernel

        # Glass is not reparameterized
        wi = torch.where(si.bsdf.is_dirac, wi, rotated_wi)
        bsdf_value = torch.where(si.bsdf.is_dirac, bsdf_value, rotated_value)
        return wi, bsdf_value, bsdf_pdf

    def trace_path(self, scene: Scene, camera: Camera):
        # Reparameterize the camera ray
        ray = camera.sample_gaussian(self.pixel_filter_sigma)
        ray = Ray(ray.origins, self.rotate(scene, ray, ray.dirs))

        L = torch.zeros_like(ray.dirs)
        β = camera.gaussian_filter_weight(ray.dirs, self.pixel_filter_sigma)

        for _ in range(self.max_depth):
            si = scene.intersect(ray)

            # Direct emission from light sources
            Le = β * si.emission
            L = L + torch.where(si.is_valid(), Le, 0.0)

            # Sample BSDF to get new ray direction and update throughput
            wi, bsdf_value, bsdf_pdf = self.sample_bsdf(scene, ray, si)
            β = β * si.path_weight(bsdf_value, bsdf_pdf)

            # Update ray for next bounce
            ray = si.spawn_ray(wi)

        return L
