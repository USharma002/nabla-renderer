import torch
from dataclasses import dataclass

from .ray import Ray
from .interaction import SurfaceInteraction
from .bsdf import CompositeBSDF
from .utils import normalize
from .texture import sample_textures, sample_normal_maps


@dataclass
class GeometryData:
    v0: torch.Tensor
    v1: torch.Tensor
    v2: torch.Tensor
    n0: torch.Tensor
    n1: torch.Tensor
    n2: torch.Tensor
    uv0: torch.Tensor
    uv1: torch.Tensor
    uv2: torch.Tensor
    tan: torch.Tensor
    bitan: torch.Tensor
    vertex_ids: torch.Tensor | None = None


@dataclass
class MaterialData:
    albedo: torch.Tensor
    emission: torch.Tensor
    bsdf_type: torch.Tensor
    roughness: torch.Tensor
    ior: torch.Tensor
    tex_idx: torch.Tensor
    normal_idx: torch.Tensor


def _empty_mesh_data(device):
    empty3 = torch.zeros(0, 3, device=device)
    empty2 = torch.zeros(0, 2, device=device)
    empty1 = torch.zeros(0, device=device)
    empty_long = torch.zeros(0, dtype=torch.long, device=device)

    geometry = GeometryData(
        empty3, empty3, empty3,
        empty3, empty3, empty3,
        empty2, empty2, empty2,
        empty3, empty3,
    )

    material = MaterialData(
        empty3, empty3,
        empty_long, empty1,
        empty1,
        empty_long, empty_long,
    )

    return geometry, material


class Mesh:
    """Triangle mesh with BVH acceleration."""

    def __init__(self, parts, textures=None, normal_maps=None, leaf_size=4, device="cuda"):
        self.parts = parts
        self.textures = textures or []
        self.normal_maps = normal_maps or []
        self.leaf_size = leaf_size
        self._bvh = None
        self._edge_adjacency = None
        self._boundary_vertex_normals = None

    def _build_topology(self, vertices):
        adjacency = torch.full(
            (vertices.shape[0], 3), -1,
            dtype=torch.long,
            device=vertices.device,
        )

        edge_faces = {}
        vertex_faces = {}
        positions = vertices.detach().cpu()

        face_offset = 0

        for part_id, (geo, _, _) in enumerate(self.parts):
            face_count = geo.v0.shape[0]

            if geo.vertex_ids is None:
                ids = [
                    [(part_id, *positions[face_offset + f, c].tolist()) for c in range(3)]
                    for f in range(face_count)
                ]
            else:
                ids = [
                    [(part_id, vertex_id) for vertex_id in face]
                    for face in geo.vertex_ids.detach().cpu().tolist()
                ]

            for local_face, face_ids in enumerate(ids):
                face = face_offset + local_face

                for vertex_id in face_ids:
                    vertex_faces.setdefault(vertex_id, []).append(face)

                for edge, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))):
                    key = tuple(sorted((face_ids[i], face_ids[j])))
                    edge_faces.setdefault(key, []).append((face, edge))

            face_offset += face_count

        face_normals = normalize(torch.linalg.cross(
            vertices[:, 1] - vertices[:, 0],
            vertices[:, 2] - vertices[:, 0],
            dim=-1,
        ))

        boundary_normals = torch.empty_like(vertices)
        face_offset = 0

        for part_id, (geo, _, _) in enumerate(self.parts):
            face_count = geo.v0.shape[0]

            if geo.vertex_ids is None:
                ids = [
                    [(part_id, *positions[face_offset + f, c].tolist()) for c in range(3)]
                    for f in range(face_count)
                ]
            else:
                ids = [
                    [(part_id, vertex_id) for vertex_id in face]
                    for face in geo.vertex_ids.detach().cpu().tolist()
                ]

            for local_face, face_ids in enumerate(ids):
                face = face_offset + local_face

                for corner, vertex_id in enumerate(face_ids):
                    boundary_normals[face, corner] = normalize(
                        face_normals[vertex_faces[vertex_id]].mean(dim=0)
                    )

            face_offset += face_count

        for edges in edge_faces.values():
            if len(edges) != 2:
                continue

            (face0, edge0), (face1, edge1) = edges
            adjacency[face0, edge0] = face1
            adjacency[face1, edge1] = face0

        return adjacency, boundary_normals.detach()

    def build_bvh(self):
        from .bvh import BVHTree

        v0 = torch.cat([geo.v0 for geo, _, _ in self.parts])

        if not len(v0):
            return

        v1 = torch.cat([geo.v1 for geo, _, _ in self.parts])
        v2 = torch.cat([geo.v2 for geo, _, _ in self.parts])

        vertices = torch.stack((v0, v1, v2), dim=1)

        if self._edge_adjacency is None or self._boundary_vertex_normals is None:
            self._edge_adjacency, self._boundary_vertex_normals = self._build_topology(vertices)

        self._bvh = BVHTree(
            v0.detach(), v1.detach(), v2.detach(),
            max_leaf_size=self.leaf_size,
        )

    def boundary_vertex_normals(self, triangle_id):
        return self._boundary_vertex_normals[triangle_id.clamp(min=0)]

    def silhouette_vertices(self, triangle_id, ray_dir):
        v0 = torch.cat([geo.v0 for geo, _, _ in self.parts]).detach()
        v1 = torch.cat([geo.v1 for geo, _, _ in self.parts]).detach()
        v2 = torch.cat([geo.v2 for geo, _, _ in self.parts]).detach()

        face_normals = normalize(torch.linalg.cross(v1 - v0, v2 - v0, dim=-1))

        orig_shape = triangle_id.shape
        triangle_id = triangle_id.reshape(-1)
        ray_dir = ray_dir.reshape(-1, 3).detach()

        safe_id = triangle_id.clamp(min=0)
        neighbors = self._edge_adjacency[safe_id]
        neighbor_normals = face_normals[neighbors.clamp(min=0)]

        back_facing = (neighbor_normals * ray_dir.unsqueeze(-2)).sum(-1) >= 0
        silhouette = (neighbors < 0) | back_facing

        e0, e1, e2 = silhouette.unbind(-1)
        vertices = torch.stack((e0 | e2, e0 | e1, e1 | e2), dim=-1)
        vertices &= (triangle_id >= 0).unsqueeze(-1)

        return vertices.reshape(*orig_shape, 3)

    def _intersect_bvh(self, ray_o, ray_d):
        v0 = torch.cat([geo.v0 for geo, _, _ in self.parts])
        v1 = torch.cat([geo.v1 for geo, _, _ in self.parts])
        v2 = torch.cat([geo.v2 for geo, _, _ in self.parts])

        t, u, v, tri_idx, hit = self._bvh.intersect(
            ray_o.detach(), ray_d.detach(),
            v0.detach(), v1.detach(), v2.detach(),
        )

        idx = tri_idx.clamp(min=0)
        return v0[idx], v1[idx], v2[idx], t, u, v, tri_idx, hit, idx

    def _differentiable_intersection(self, ray_o, ray_d, v0, v1, v2, u, v, t, hit):
        e1, e2 = v1 - v0, v2 - v0

        h = torch.linalg.cross(ray_d, e2, dim=-1)
        a = (e1 * h).sum(-1, keepdim=True)
        f = 1.0 / torch.where(a >= 0, a + 1e-8, a - 1e-8)

        s = ray_o - v0
        u_new = f * (s * h).sum(-1, keepdim=True)

        q = torch.linalg.cross(s, e1, dim=-1)
        v_new = f * (ray_d * q).sum(-1, keepdim=True)
        t_new = f * (e2 * q).sum(-1, keepdim=True)

        u = torch.where(hit, u_new.squeeze(-1), u)
        v = torch.where(hit, v_new.squeeze(-1), v)
        t = torch.where(hit, t_new.squeeze(-1), t)

        return 1 - u - v, u, v, t

    def _surface_properties(self, idx, w, u, v, hit):
        geometry = [p[0] for p in self.parts]
        materials = [p[1] for p in self.parts]

        albedo = torch.cat([m.albedo for m in materials])[idx]
        emission = torch.cat([m.emission for m in materials])[idx]

        bsdf_type = torch.cat([m.bsdf_type for m in materials])[idx]
        roughness = torch.cat([m.roughness for m in materials])[idx]
        ior = torch.cat([m.ior for m in materials])[idx]

        tex_idx = torch.cat([m.tex_idx for m in materials])
        normal_idx = torch.cat([m.normal_idx for m in materials])

        normal = normalize(
            w[..., None] * torch.cat([g.n0 for g in geometry])[idx]
            + u[..., None] * torch.cat([g.n1 for g in geometry])[idx]
            + v[..., None] * torch.cat([g.n2 for g in geometry])[idx]
        )

        if len(self.textures) or len(self.normal_maps):
            uv0 = torch.cat([g.uv0 for g in geometry])[idx]
            uv1 = torch.cat([g.uv1 for g in geometry])[idx]
            uv2 = torch.cat([g.uv2 for g in geometry])[idx]
            uv = w[..., None] * uv0 + u[..., None] * uv1 + v[..., None] * uv2

            if len(self.textures):
                albedo = sample_textures(uv, tex_idx[idx], self.textures, albedo)

            if len(self.normal_maps):
                T = torch.cat([g.tan for g in geometry])[idx]
                normal = sample_normal_maps(uv, normal_idx[idx], self.normal_maps, normal, T)

        emission = emission * hit[..., None]

        return albedo, emission, normal, bsdf_type, roughness, ior

    def intersect(self, ray: Ray) -> SurfaceInteraction:
        if self._bvh is None:
            self.build_bvh()

        lead_shape = ray.origins.shape[:-1]
        ray_o = ray.origins.reshape(-1, 3)
        ray_d = ray.dirs.reshape(-1, 3)

        v0, v1, v2, t, u, v, tri_idx, hit, idx = self._intersect_bvh(ray_o, ray_d)
        w, u, v, t = self._differentiable_intersection(
            ray_o, ray_d, v0, v1, v2, u, v, t, hit
        )

        hit_pos = w[..., None] * v0 + u[..., None] * v1 + v[..., None] * v2

        detached_w, detached_u, detached_v = w.detach(), u.detach(), v.detach()
        motion_pos = (
            detached_w[..., None] * v0
            + detached_u[..., None] * v1
            + detached_v[..., None] * v2
        )
        motion_pos = torch.nan_to_num(motion_pos)

        geometric_normal = normalize(torch.linalg.cross(
            v1 - v0, v2 - v0, dim=-1
        ))
        default_normal = torch.tensor([0., 1., 0.], device=ray_o.device)
        geometric_normal = torch.where(hit[..., None], geometric_normal, default_normal)

        color, emit, normal, bsdf_type, roughness, ior = self._surface_properties(
            idx, w, u, v, hit
        )

        normal = torch.where(hit[..., None], normal, default_normal)
        t = torch.where(hit, t, torch.full_like(t, 1e6))

        hit_pos = torch.nan_to_num(hit_pos)
        normal = torch.nan_to_num(normal)
        emit = torch.nan_to_num(emit)

        obj_ids = torch.cat([
            torch.full((geo.v0.shape[0],), i, dtype=torch.long, device=ray_o.device)
            for i, (geo, _, _) in enumerate(self.parts)
        ])[idx]

        obj_ids = torch.where(hit, obj_ids, torch.full_like(obj_ids, -1))
        triangle_id = torch.where(hit, tri_idx, torch.full_like(tri_idx, -1))
        barycentric = torch.stack((w, u, v), dim=-1)

        def reshape(x, extra=()):
            return x.reshape(*lead_shape, *extra)

        bsdf = CompositeBSDF(
            reshape(bsdf_type),
            reshape(color, (3,)),
            reshape(roughness),
            reshape(ior),
        )

        return SurfaceInteraction(
            t=reshape(t),
            p=reshape(hit_pos, (3,)),
            n=reshape(normal, (3,)),
            emission=reshape(emit, (3,)),
            bsdf=bsdf,
            motion_pos=reshape(motion_pos, (3,)),
            shape=reshape(obj_ids),
            prim_index=reshape(triangle_id),
            uv=reshape(barycentric, (3,)),
            geometric_normal=reshape(geometric_normal, (3,)),
        )