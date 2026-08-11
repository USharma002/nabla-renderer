import torch

from .utils import normalize

class Frame:
    def __init__(self, n: torch.Tensor):
        # Initialize a local coordinate frame based on the provided normal vector `n`.
        self.n = normalize(n)

        # compute the tangent and bitangent vectors to form an orthonormal basis with the normal vector
        up = torch.where(
            self.n[..., 2:3].abs() < 0.9,
            torch.tensor([0.0, 0.0, 1.0], device=self.n.device, dtype=self.n.dtype),
            torch.tensor([1.0, 0.0, 0.0], device=self.n.device, dtype=self.n.dtype),
        )

        self.tangent = normalize(torch.cross(up, self.n, dim=-1))
        self.bitangent = torch.cross(self.n, self.tangent, dim=-1)

    def to_world(self, v: torch.Tensor) -> torch.Tensor:
        return v[..., 0:1] * self.tangent + v[..., 1:2] * self.bitangent + v[..., 2:3] * self.n

    def to_local(self, v: torch.Tensor) -> torch.Tensor:
        return torch.stack((
            (v * self.tangent).sum(-1),
            (v * self.bitangent).sum(-1),
            (v * self.n).sum(-1),
        ), dim=-1)
