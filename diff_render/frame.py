import torch

from .utils import dot, normalize


class Frame:
    """Local coordinate frame around a normal, which becomes the z axis."""

    def __init__(self, n: torch.Tensor):
        self.n = normalize(n)

        # Pick a helper axis that is not parallel to the normal
        z_axis = self.n.new_tensor([0.0, 0.0, 1.0])
        x_axis = self.n.new_tensor([1.0, 0.0, 0.0])
        up = torch.where(self.n[..., 2:3].abs() < 0.9, z_axis, x_axis)

        self.tangent = normalize(torch.linalg.cross(up, self.n))
        self.bitangent = torch.linalg.cross(self.n, self.tangent)

    def to_world(self, v: torch.Tensor) -> torch.Tensor:
        x = v[..., 0:1]
        y = v[..., 1:2]
        z = v[..., 2:3]
        return x * self.tangent + y * self.bitangent + z * self.n

    def to_local(self, v: torch.Tensor) -> torch.Tensor:
        x = dot(v, self.tangent)
        y = dot(v, self.bitangent)
        z = dot(v, self.n)
        return torch.cat((x, y, z), dim=-1)
