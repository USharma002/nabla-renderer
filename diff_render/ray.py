import torch


class Ray:
    def __init__(self, origins: torch.Tensor, dirs: torch.Tensor):
        self.origins = origins
        self.dirs = dirs

    def detach(self) -> "Ray":
        return Ray(self.origins.detach(), self.dirs.detach())
