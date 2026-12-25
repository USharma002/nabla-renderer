import math

import torch

from .ray import Ray
from .utils import dot, normalize


class Camera:
    """Pinhole perspective camera."""

    def __init__(self, pos=(0.0, 1.1, 2.2), target=(0.0, 0.35, -0.4), up=(0.0, 1.0, 0.0),
                 fov=60.0, res=128, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        if isinstance(res, (tuple, list)):
            self.width, self.height = res
        else:
            self.width, self.height = res, res

        # Size of the image plane at distance 1
        self.half_h = math.tan(math.radians(fov) / 2.0)
        self.half_w = self.half_h * self.width / self.height

        self.look_at(pos, target, up)

    def look_at(self, pos, target, up=(0.0, 1.0, 0.0)):
        """Set the camera pose."""
        pos = torch.as_tensor(pos, dtype=torch.float32, device=self.device)
        target = torch.as_tensor(target, dtype=torch.float32, device=self.device)
        up = torch.as_tensor(up, dtype=torch.float32, device=self.device)

        self.forward = normalize(target - pos)
        self.right = normalize(torch.linalg.cross(self.forward, up))
        self.up = torch.linalg.cross(self.right, self.forward)

        self.origins = pos.expand(self.height, self.width, 3)

    def _pixel_centers(self):
        """Pixel centers (x, y) in pixel units."""
        y = torch.arange(self.height, device=self.device) + 0.5
        x = torch.arange(self.width, device=self.device) + 0.5
        y, x = torch.meshgrid(y, x, indexing='ij')
        return x, y

    def _rays(self, offset_x, offset_y):
        """Rays through the pixel centers, shifted by an offset in pixels."""
        x, y = self._pixel_centers()

        # Pixel units -> image plane
        x = (2.0 * (x + offset_x) / self.width - 1.0) * self.half_w
        y = (1.0 - 2.0 * (y + offset_y) / self.height) * self.half_h

        dirs = x[..., None] * self.right + y[..., None] * self.up + self.forward
        return Ray(self.origins, normalize(dirs))

    def sample(self):
        """One jittered ray per pixel (box filter)."""
        offset = torch.rand(2, self.height, self.width, device=self.device) - 0.5
        return self._rays(offset[0], offset[1])

    def sample_gaussian(self, sigma=0.5, truncation=4.0):
        """One ray per pixel from a Gaussian filter, truncated at `truncation` sigmas."""
        u = torch.rand(2, self.height, self.width, device=self.device)

        cdf_max = 1.0 - math.exp(-0.5 * truncation ** 2)
        radius = sigma * torch.sqrt(-2.0 * torch.log1p(-u[0] * cdf_max))
        angle = 2.0 * math.pi * u[1]

        return self._rays(radius * torch.cos(angle), radius * torch.sin(angle))

    def gaussian_filter_weight(self, dirs, sigma=0.5):
        """
        Weight with value 1 and the derivative of the Gaussian pixel filter.

        Needed when a boundary estimator moves a ray that was sampled from the filter.
        """
        center_x, center_y = self._pixel_centers()

        # Project the directions back to pixel units
        z = dot(dirs, self.forward)[..., 0]
        plane_x = dot(dirs, self.right)[..., 0] / z
        plane_y = dot(dirs, self.up)[..., 0] / z
        x = (plane_x / self.half_w + 1.0) * 0.5 * self.width
        y = (1.0 - plane_y / self.half_h) * 0.5 * self.height

        # The last term converts from image plane area to solid angle
        distance2 = (x - center_x) ** 2 + (y - center_y) ** 2
        log_filter = -distance2 / (2.0 * sigma ** 2) - 3.0 * torch.log(z)

        return torch.exp(log_filter - log_filter.detach())[..., None]
