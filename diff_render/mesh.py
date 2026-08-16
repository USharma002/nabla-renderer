import torch

from .utils import normalize

# Proxy to edit mesh attributes in a scene. 
# This is a convenience class to allow users to modify mesh attributes without directly accessing the underlying data structures.
class MeshProxy:
    GEO_ATTRS = {"v0", "v1", "v2", "n0", "n1", "n2", "uv0", "uv1", "uv2", "tan", "bitan"}
    MAT_ATTRS = {"albedo", "emission", "bsdf_type", "roughness", "ior", "tex_idx", "normal_idx"}

    def __init__(self, scene, mesh_id, part_idx):
        object.__setattr__(self, "_scene", scene)
        object.__setattr__(self, "id", mesh_id)
        object.__setattr__(self, "part_idx", part_idx)

    @property
    def _part(self):
        return self._scene._parts[self.part_idx]

    def __getattr__(self, name):
        geo, mat, _ = self._part

        if name in self.GEO_ATTRS:
            return getattr(geo, name)
        if name in self.MAT_ATTRS:
            return getattr(mat, name)

        raise AttributeError(name)

    def __setattr__(self, name, value):
        geo, mat, _ = self._part

        if name in self.GEO_ATTRS:
            value = torch.as_tensor(value, dtype=torch.float32, device=geo.v0.device)
            setattr(geo, name, value)

            if name in {"v0", "v1", "v2"}:
                if self._scene._mesh is not None:
                    self._scene._mesh.invalidate_topology()
                    self._scene._mesh.build_bvh()
            return

        if name in self.MAT_ATTRS:
            if name in {"bsdf_type", "tex_idx", "normal_idx"}:
                dtype = torch.long
            else:
                dtype = torch.float32

            tensor_val = torch.as_tensor(value, dtype=dtype, device=mat.albedo.device)
            target_tensor = getattr(mat, name)
            if target_tensor.ndim == 2 and tensor_val.ndim == 1:
                tensor_val = tensor_val.unsqueeze(0).expand_as(target_tensor).contiguous()
            elif target_tensor.ndim == 1 and tensor_val.ndim == 0:
                tensor_val = tensor_val.expand_as(target_tensor).contiguous()

            setattr(mat, name, tensor_val)
            return

        object.__setattr__(self, name, value)

    def translate(self, offset=(0.0, 0.0, 0.0)):
        geo, _, _ = self._part
        offset = torch.as_tensor(offset, dtype=torch.float32, device=geo.v0.device)

        geo.v0 = geo.v0 + offset
        geo.v1 = geo.v1 + offset
        geo.v2 = geo.v2 + offset

        if self._scene._mesh is not None:
            self._scene._mesh.invalidate_topology()
            self._scene._mesh.build_bvh()

    def apply_transform(self, matrix):
        geo, _, _ = self._part
        matrix = torch.as_tensor(matrix, dtype=torch.float32, device=geo.v0.device)

        R, t = matrix[:3, :3], matrix[:3, 3]

        geo.v0 = geo.v0 @ R.T + t
        geo.v1 = geo.v1 @ R.T + t
        geo.v2 = geo.v2 @ R.T + t

        normal_matrix = torch.linalg.inv(R).T
        geo.n0 = normalize(geo.n0 @ normal_matrix.T)
        geo.n1 = normalize(geo.n1 @ normal_matrix.T)
        geo.n2 = normalize(geo.n2 @ normal_matrix.T)

        geo.tan = normalize(geo.tan @ R.T)
        geo.bitan = normalize(geo.bitan @ R.T)

        if self._scene._mesh is not None:
            self._scene._mesh.invalidate_topology()
            self._scene._mesh.build_bvh()