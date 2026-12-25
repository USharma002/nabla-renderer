from dataclasses import dataclass

import numpy as np
import torch

from .bsdf import BSDFType
from .utils import dot, normalize


@dataclass
class Mesh:
    """
    A triangle mesh with F triangles, V vertices and P positions.

    Vertices at the same place share one position, even if their normals or texture
    coordinates differ. Materials hold one value per mesh, or one per triangle.
    """

    faces: torch.Tensor           # (F, 3) vertex indices
    positions: torch.Tensor       # (P, 3)
    position_index: torch.Tensor  # (V,)   position of each vertex
    normals: torch.Tensor | None  # (V, 3) None: compute them from the positions
    texcoords: torch.Tensor       # (V, 2)

    albedo: torch.Tensor          # (3,) or (F, 3)
    emission: torch.Tensor        # (3,) or (F, 3)
    roughness: torch.Tensor       # (1,) or (F, 1)
    ior: torch.Tensor             # (1,) or (F, 1)
    bsdf_type: BSDFType = BSDFType.DIFFUSE

    texture: torch.Tensor | None = None     # (H, W, 3)
    normal_map: torch.Tensor | None = None  # (H, W, 3)

    @classmethod
    def from_trimesh(cls, mesh, device, albedo=(0.8, 0.8, 0.8), emission=(0.0, 0.0, 0.0),
                     roughness=1.0, ior=1.5, **kwargs):
        def to_tensor(x):
            return torch.as_tensor(x, dtype=torch.float32, device=device)

        vertices = np.array(mesh.vertices, dtype=np.float32)
        positions, position_index = merge_duplicates(vertices)

        texcoords = getattr(mesh.visual, "uv", None)
        if texcoords is None or len(texcoords) == 0:
            texcoords = np.zeros((len(vertices), 2))

        return cls(
            faces=torch.as_tensor(mesh.faces.copy(), dtype=torch.long, device=device),
            positions=to_tensor(positions),
            position_index=torch.as_tensor(position_index, device=device),
            normals=to_tensor(mesh.vertex_normals.copy()),
            texcoords=to_tensor(texcoords),
            albedo=to_tensor(albedo),
            emission=to_tensor(emission),
            roughness=to_tensor([roughness]),
            ior=to_tensor([ior]),
            **kwargs,
        )

    @property
    def triangles(self) -> torch.Tensor:
        """Positions of the triangle corners, (F, 3, 3)."""
        return self.positions[self.position_index[self.faces]]

    @property
    def corner_normals(self) -> torch.Tensor:
        """Normals of the triangle corners, (F, 3, 3)."""
        if self.normals is not None:
            return self.normals[self.faces]

        normals = vertex_normals(self.triangles, self.faces, len(self.position_index))
        return normals[self.faces]

    @property
    def corner_texcoords(self) -> torch.Tensor:
        """Texture coordinates of the triangle corners, (F, 3, 2)."""
        return self.texcoords[self.faces]

    def translate(self, offset):
        offset = torch.as_tensor(offset, dtype=torch.float32, device=self.positions.device)
        self.positions = self.positions + offset


def merge_duplicates(points):
    """Remove duplicate points. Returns the unique points and the index of each input point."""
    _, first, index = np.unique(points, axis=0, return_index=True, return_inverse=True)

    # np.unique sorts the points, so restore their original order
    order = np.argsort(first)
    new_index = np.argsort(order)

    return points[first[order]], new_index[index.reshape(-1)]


def triangle_normals(triangles):
    v0, v1, v2 = triangles.unbind(dim=1)
    return normalize(torch.linalg.cross(v1 - v0, v2 - v0))


def vertex_normals(triangles, faces, num_vertices):
    """Average the normals of the triangles around each vertex, weighted by their angle."""
    to_next = triangles.roll(-1, dims=1) - triangles
    to_previous = triangles.roll(1, dims=1) - triangles

    cos_angle = dot(normalize(to_next), normalize(to_previous))
    angle = torch.acos(cos_angle.clamp(-1.0 + 1e-6, 1.0 - 1e-6))

    # Triangles without area have no meaningful normal
    area = torch.linalg.cross(to_next[:, 0], to_previous[:, 0]).norm(dim=-1)
    longest_edge2 = dot(to_next, to_next)[..., 0].amax(dim=-1)
    has_area = area > 1e-5 * longest_edge2

    weighted = angle * triangle_normals(triangles)[:, None]
    weighted = torch.where(has_area[:, None, None], weighted, 0.0)

    normals = torch.zeros(num_vertices, 3, device=triangles.device)
    normals = normals.index_add(0, faces.flatten(), weighted.reshape(-1, 3))
    return normalize(normals)
