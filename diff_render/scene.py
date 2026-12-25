import torch

from .bsdf import BSDF
from .bvh import BVH
from .interaction import SurfaceInteraction
from .mesh import Mesh, triangle_normals
from .parameters import SceneParameters
from .ray import Ray
from .texture import apply_normal_maps, apply_textures, tangent_frame
from .utils import dot, normalize


class Scene:
    def __init__(self):
        self.meshes = {}
        self._bvh = None

    def add_mesh(self, mesh: Mesh, name: str = None):
        if name is None:
            name = f"mesh_{len(self.meshes)}"

        if name in self.meshes:
            raise ValueError(f"There already is a mesh named '{name}'")

        self.meshes[name] = mesh

    def get_mesh(self, name: str) -> Mesh:
        return self.meshes[name]

    def parameters(self) -> SceneParameters:
        """All tensors in the scene by name, e.g. "teapot.albedo"."""
        return SceneParameters(self)

    def gather(self, attribute: str) -> torch.Tensor:
        """Concatenate an attribute of all meshes, with one entry per triangle."""
        values = []

        for mesh in self.meshes.values():
            value = torch.as_tensor(getattr(mesh, attribute), device=mesh.positions.device)

            # Repeat values that are shared by the whole mesh
            if value.ndim < 2:
                value = value.expand(len(mesh.faces), value.numel())

            values.append(value)

        return torch.cat(values)

    def mesh_index(self) -> torch.Tensor:
        """Index of the mesh that each triangle belongs to."""
        indices = []

        for i, mesh in enumerate(self.meshes.values()):
            index = torch.full((len(mesh.faces), 1), i, device=mesh.positions.device)
            indices.append(index)

        return torch.cat(indices)

    def _find_triangles(self, ray_o, ray_d, triangles):
        """Index of the closest triangle for each ray, or -1."""
        ray_o = ray_o.detach()
        ray_d = ray_d.detach()
        triangles = triangles.detach()

        # Rebuild the BVH if the geometry changed
        if self._bvh is None or not torch.equal(self._bvh.triangles, triangles):
            self._bvh = BVH(triangles)

        return self._bvh.intersect(ray_o, ray_d)

    def intersect(self, ray: Ray) -> SurfaceInteraction:
        shape = ray.dirs.shape[:-1]
        ray_o = ray.origins.reshape(-1, 3)
        ray_d = ray.dirs.reshape(-1, 3)

        # Find the closest triangle (not differentiable)
        triangles = self.gather("triangles")
        idx = self._find_triangles(ray_o, ray_d, triangles)
        valid = (idx >= 0)[:, None]
        idx = idx.clamp(min=0)

        # Intersect that triangle again, with gradients
        corners = triangles[idx]
        t, barycentric = intersect_triangle(ray_o, ray_d, corners, valid)

        # Interpolate the geometry
        p = interpolate(corners, barycentric)
        motion_p = interpolate(corners, barycentric.detach())
        geometric_n = triangle_normals(corners)

        corner_normals = self.gather("corner_normals")[idx]
        n = normalize(interpolate(corner_normals, barycentric))

        # Look up the material
        mesh_index = self.mesh_index()[idx]
        bsdf_type = self.gather("bsdf_type")[idx]
        albedo = self.gather("albedo")[idx]
        roughness = self.gather("roughness")[idx]
        ior = self.gather("ior")[idx]
        emission = self.gather("emission")[idx]

        # Apply textures and normal maps
        textures = [mesh.texture for mesh in self.meshes.values()]
        normal_maps = [mesh.normal_map for mesh in self.meshes.values()]

        if any(image is not None for image in textures + normal_maps):
            corner_uvs = self.gather("corner_texcoords")[idx]
            uv = interpolate(corner_uvs, barycentric)
            tangent, bitangent = tangent_frame(corners, corner_uvs)

            albedo = apply_textures(textures, mesh_index[:, 0], uv, albedo)
            n = apply_normal_maps(normal_maps, mesh_index[:, 0], uv, n, tangent, bitangent)

        # Back to the shape of the input rays
        def unflatten(x):
            return x.reshape(*shape, x.shape[-1])

        bsdf = BSDF(
            unflatten(bsdf_type),
            unflatten(albedo),
            unflatten(roughness),
            unflatten(ior),
        )

        return SurfaceInteraction(
            valid=unflatten(valid),
            t=unflatten(t),
            p=unflatten(p),
            motion_p=unflatten(motion_p),
            n=unflatten(n),
            geometric_n=unflatten(geometric_n),
            barycentric=unflatten(barycentric),
            triangle=idx.reshape(shape),
            mesh=unflatten(mesh_index),
            emission=unflatten(emission),
            bsdf=bsdf,
        )


def interpolate(corner_values, barycentric):
    return (barycentric[..., None] * corner_values).sum(dim=1)


def intersect_triangle(ray_o, ray_d, corners, valid):
    """Moller-Trumbore. Returns the distance t and the barycentric coordinates."""
    v0, v1, v2 = corners.unbind(dim=1)
    e1 = v1 - v0
    e2 = v2 - v0
    s = ray_o - v0

    h = torch.linalg.cross(ray_d, e2)
    q = torch.linalg.cross(s, e1)
    det = torch.where(valid, dot(e1, h), 1.0)

    u = torch.where(valid, dot(s, h) / det, 0.0)
    v = torch.where(valid, dot(ray_d, q) / det, 0.0)
    t = torch.where(valid, dot(e2, q) / det, 1e6)

    barycentric = torch.cat((1.0 - u - v, u, v), dim=-1)
    return t, barycentric
