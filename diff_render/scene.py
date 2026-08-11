import torch

from .ray import Ray
from .mesh import MeshProxy
from .interaction import SurfaceInteraction
from .primitives import Mesh, GeometryData, MaterialData, _empty_mesh_data

class Scene:
    def __init__(self):
        self._parts = []           # (geometry, material, mesh_id)
        self.mesh_map = {}         # mesh_id -> part_idx
        self.textures = []         # List of texture maps (torch.Tensor)
        self.normal_maps = []      # List of normal maps (torch.Tensor)
        self._mesh = None          # Mesh object representing the entire scene

    def add_texture(self, texture: torch.Tensor) -> int:
        self.textures.append(texture)
        self._mesh = None
        return len(self.textures) - 1 # Return the index of the newly added texture

    def add_normal_map(self, normal_map: torch.Tensor) -> int:
        self.normal_maps.append(normal_map)
        self._mesh = None 
        return len(self.normal_maps) - 1 # Return the index of the newly added normal map

    def add_mesh(self, geometry: GeometryData, material: MaterialData, mesh_id=None):
        mesh_id = mesh_id or f"mesh_{len(self._parts)}"
        self._parts.append((geometry, material, mesh_id))
        self._mesh = None

    def build(self):
        self.mesh_map.clear()

        # If no meshes have been added, create an empty mesh to avoid errors during intersection tests.
        if not self._parts:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            geometry, material = _empty_mesh_data(device)
            self._mesh = Mesh([(geometry, material, "empty")])
        else:
            for i, (_, _, mesh_id) in enumerate(self._parts):
                self.mesh_map[mesh_id] = i

            self._mesh = Mesh(self._parts, textures=self.textures, normal_maps=self.normal_maps)

        # Build the BVH for the mesh to accelerate ray intersection tests.
        self._mesh.build_bvh()

    def get_mesh(self, mesh_id: str) -> MeshProxy:
        # Return a proxy object for the mesh with the given mesh_id. See mesh.pt for detiails.
        return MeshProxy(self, mesh_id, self.mesh_map[mesh_id])

    def intersect(self, ray: Ray) -> SurfaceInteraction:
        # Intersect the ray with the scene's mesh and return a SurfaceInteraction object containing intersection details.
        return self._mesh.intersect(ray)