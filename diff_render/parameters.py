from collections.abc import Mapping

import torch

ATTRIBUTES = (
    "positions",
    "normals",
    "texcoords",
    "albedo",
    "emission",
    "roughness",
    "ior",
    "texture",
    "normal_map",
)


class SceneParameters(Mapping):
    """Dictionary of all tensors in a scene, with names like "teapot.albedo"."""

    def __init__(self, scene):
        self.scene = scene

    def optimize(self, keys) -> list[torch.Tensor]:
        """Turn on gradients for the given parameters and return them for the optimizer."""
        leaves = {}
        for key in keys:
            leaves[key] = self[key].detach().clone().requires_grad_()

        # Setting positions discards the normals, so set the normals last
        for key in sorted(leaves, key=lambda key: key.endswith(".normals")):
            self[key] = leaves[key]

        return list(leaves.values())

    def _find(self, key):
        """Split "mesh.attribute" into the mesh and the attribute name."""
        name, _, attribute = key.rpartition(".")

        if name not in self.scene.meshes or attribute not in ATTRIBUTES:
            available = ", ".join(self)
            raise KeyError(f"No parameter '{key}'. Available: {available}")

        return self.scene.meshes[name], attribute

    def __getitem__(self, key) -> torch.Tensor:
        mesh, attribute = self._find(key)
        value = getattr(mesh, attribute)

        if value is None:
            raise KeyError(f"'{key}' is not set")
        return value

    def __setitem__(self, key, value):
        mesh, attribute = self._find(key)
        value = torch.as_tensor(value, dtype=torch.float32, device=mesh.positions.device)
        setattr(mesh, attribute, value)

        # The old normals no longer fit, so compute them from the new positions
        if attribute == "positions":
            mesh.normals = None

    def __iter__(self):
        for name, mesh in self.scene.meshes.items():
            for attribute in ATTRIBUTES:
                if getattr(mesh, attribute) is not None:
                    yield f"{name}.{attribute}"

    def __len__(self):
        return len(list(iter(self)))

    def __repr__(self):
        lines = [f"{key:32} {tuple(self[key].shape)}" for key in self]
        return "\n".join(lines)
