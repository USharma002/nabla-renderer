import math

import torch

from .camera import Camera
from .mesh import triangle_normals, vertex_normals
from .path import PathTracer
from .ray import Ray
from .scene import Scene
from .utils import dot, normalize
from .vmf import vmf_normalization, vmf_sample


class BoundaryTest:
    """
    Boundary test B: 0 on silhouettes, positive elsewhere.

    Uses the distance to silhouette edges instead of the paper's per-vertex test, which is
    0 everywhere on a simple quad.
    """

    @torch.no_grad()
    def __init__(self, scene: Scene):
        triangles = scene.gather("triangles")
        self.face_normals = triangle_normals(triangles)

        # Number the positions across all meshes
        faces = []
        num_positions = 0

        for mesh in scene.meshes.values():
            mesh_faces = mesh.position_index[mesh.faces]
            faces.append(mesh_faces + num_positions)
            num_positions += len(mesh.positions)

        faces = torch.cat(faces)

        self.neighbors = self._find_neighbors(faces, num_positions)
        self.corner_normals = vertex_normals(triangles, faces, num_positions)[faces]

    @staticmethod
    def _find_neighbors(faces, num_positions):
        """Triangle on the other side of each edge (01, 12, 20), or -1."""
        # Give both directions of an edge the same id
        start = faces.flatten()
        end = faces.roll(-1, dims=1).flatten()
        edge_id = torch.minimum(start, end) * num_positions + torch.maximum(start, end)

        # Sort, so that the two triangles of an edge are next to each other
        edge_id, order = edge_id.sort()
        is_shared = edge_id[:-1] == edge_id[1:]
        first = order[:-1][is_shared]
        second = order[1:][is_shared]

        neighbors = torch.full_like(order, -1)
        neighbors[first] = second // 3
        neighbors[second] = first // 3
        return neighbors.reshape(-1, 3)

    def __call__(self, si, direction):
        barycentric = si.barycentric.detach().clamp(min=0.0)

        # An edge is a silhouette if it is open, or if its triangles face opposite ways
        neighbors = self.neighbors[si.triangle]
        neighbor_normals = self.face_normals[neighbors]
        side = dot(self.face_normals[si.triangle], direction) >= 0.0
        neighbor_side = dot(neighbor_normals, direction[..., None, :])[..., 0] >= 0.0
        is_silhouette = (neighbors < 0) | (side != neighbor_side)

        # The distance to an edge is the barycentric coordinate of the opposite corner
        edge_distance = barycentric.roll(-2, dims=-1)
        edge_distance = torch.where(is_silhouette, edge_distance, 1.0)
        edge_distance = edge_distance.amin(dim=-1, keepdim=True)

        # Curved surfaces approach the silhouette where they turn away from the viewer
        corner_normals = self.corner_normals[si.triangle]
        normal = normalize((barycentric[..., None] * corner_normals).sum(dim=-2))
        cos_theta = dot(normal, direction)

        B = edge_distance * cos_theta ** 2
        return torch.where(si.is_valid(), B, 1.0)


class WarpPathTracer(PathTracer):
    """
    Warped-area sampling (Bangaru et al. 2020).

    The paper uses falloff=1, but falloff=3 is more accurate on triangle meshes.
    """

    def __init__(self, max_depth=5, num_samples=128, num_probes=8, kappa=1e4,
                 falloff=3.0, pixel_filter_sigma=0.5, unbiased=False, rr_probability=1.0 / 8.0):
        super().__init__(max_depth, num_samples)
        self.num_probes = num_probes
        self.kappa = kappa
        self.falloff = falloff
        self.pixel_filter_sigma = pixel_filter_sigma
        self.unbiased = unbiased
        self.rr_probability = rr_probability

    def trace_probes(self, scene, boundary, ray, num_probes):
        """Trace rays around `ray`. Returns their weights w, dw and the scene motion V."""
        center = ray.dirs.detach().expand(num_probes, *ray.dirs.shape)
        origin = ray.origins.expand_as(center)
        direction = vmf_sample(center, self.kappa)
        si = scene.intersect(Ray(origin.detach(), direction))

        # 1 - cos(theta), in a form that is accurate for small angles
        offset = direction - center
        one_minus_cos = dot(offset, offset) / 2.0
        exp = torch.exp(self.kappa * one_minus_cos)
        pdf = vmf_normalization(self.kappa) / exp

        # Weights w = 1 / (D + B)^falloff
        D = torch.expm1(self.kappa * one_minus_cos)
        B = boundary(si, direction)
        denom = (D + B).clamp(min=1e-4)
        w = denom ** -self.falloff / pdf

        # Derivative of the weights with respect to the ray direction
        tangent = direction - center * dot(center, direction)
        dw = self.falloff * self.kappa * exp * tangent * denom ** (-self.falloff - 1.0) / pdf

        # Change of the direction towards the hit point, Eq. (6)
        motion = si.motion_p - origin
        motion = motion - motion.detach()
        V = (motion - direction * dot(direction, motion)) / si.t.detach()
        V = torch.where(si.is_valid(), V, 0.0)

        return w, dw, V

    def sample_num_probes(self):
        """Choose the number of probes with Russian roulette."""
        u = torch.rand(()).item()
        return int(math.log1p(-u) / math.log1p(-self.rr_probability)) + 1

    def debias(self, estimates):
        """Telescoping sum over estimates with an increasing number of probes."""
        num_probes = len(estimates)
        index = torch.arange(num_probes, device=estimates.device)
        survival = (1.0 - self.rr_probability) ** index
        survival = survival.reshape(-1, *[1] * (estimates.ndim - 1))

        zero = torch.zeros_like(estimates[:1])
        differences = torch.diff(estimates, dim=0, prepend=zero)
        return (differences / survival).sum(0)

    def estimate_warp(self, scene, boundary, ray):
        """Warp of the ray direction and its divergence. Both are 0, but have gradients."""
        if self.unbiased:
            num_probes = self.sample_num_probes()
        else:
            num_probes = self.num_probes

        w, dw, V = self.trace_probes(scene, boundary, ray, num_probes)

        # Normalization 1 / Z and its derivative
        if self.unbiased:
            Z = w.cumsum(0)
            dZ = dw.cumsum(0)
            inv_Z = self.debias(1.0 / Z)
            d_inv_Z = self.debias(-dZ / Z ** 2)
        else:
            Z = w.sum(0)
            dZ = dw.sum(0)
            inv_Z = 1.0 / Z
            d_inv_Z = -dZ / Z ** 2

        weighted_V = (w * V).sum(0)
        warp = weighted_V * inv_Z
        divergence = dot(dw, V).sum(0) * inv_Z + dot(weighted_V, d_inv_Z)
        return warp, divergence

    def sample_bsdf(self, scene, boundary, ray, si):
        """Sample the BSDF and warp the sampled direction."""
        wo = -ray.dirs
        wi, bsdf_value, bsdf_pdf = si.bsdf.sample(wo, si.n)

        warp, divergence = self.estimate_warp(scene, boundary, si.spawn_ray(wi))
        warped_wi = normalize(wi + warp)
        warped_value = si.bsdf.eval(wo, si.n, warped_wi) * (1.0 + divergence)

        # Glass is not warped
        wi = torch.where(si.bsdf.is_dirac, wi, warped_wi)
        bsdf_value = torch.where(si.bsdf.is_dirac, bsdf_value, warped_value)
        return wi, bsdf_value, bsdf_pdf

    def trace_path(self, scene: Scene, camera: Camera):
        boundary = BoundaryTest(scene)

        # Warp the camera ray
        ray = camera.sample_gaussian(self.pixel_filter_sigma)
        warp, divergence = self.estimate_warp(scene, boundary, ray)
        ray = Ray(ray.origins, normalize(ray.dirs + warp))

        L = torch.zeros_like(ray.dirs)
        filter_weight = camera.gaussian_filter_weight(ray.dirs, self.pixel_filter_sigma)
        β = (1.0 + divergence) * filter_weight

        for _ in range(self.max_depth):
            si = scene.intersect(ray)

            # Direct emission from light sources
            Le = β * si.emission
            L = L + torch.where(si.is_valid(), Le, 0.0)

            # Sample BSDF to get new ray direction and update throughput
            wi, bsdf_value, bsdf_pdf = self.sample_bsdf(scene, boundary, ray, si)
            β = β * si.path_weight(bsdf_value, bsdf_pdf)

            # Update ray for next bounce
            ray = si.spawn_ray(wi)

        return L
