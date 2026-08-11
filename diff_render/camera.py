import torch
import torch.nn.functional as F
from .ray import Ray


class Camera:
    """Pinhole perspective camera."""

    def __init__(self, pos=[0.0, 1.1, 2.2], target=[0.0, 0.35, -0.4], up=[0.0, 1.0, 0.0], fov=60.0, res=128, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # Set camera parameters
        self.fov = torch.as_tensor(float(fov), device=self.device)                          # in degrees
        self.width, self.height = (res if isinstance(res, (tuple, list)) else (res, res))   # in pixels (for now assuming square pixels)

        self.up = torch.as_tensor(up, dtype=torch.float32, device=self.device)              # world up vector
        self.look_at(pos, target)                                                           # compute camera basis vectors and pixel area

    def look_at(self, pos, target, up=None):
        """Set camera pose and compute basis vectors."""

        self.pos = torch.as_tensor(pos, dtype=torch.float32, device=self.device)
        self.target = torch.as_tensor(target, dtype=torch.float32, device=self.device)

        if up is not None:
            self.up = torch.as_tensor(up, dtype=torch.float32, device=self.device)

        # Compute camera basis vectors
        self.forward = F.normalize(self.target - self.pos, dim=0)
        self.right = F.normalize(torch.linalg.cross(self.forward, self.up), dim=0)
        self.cam_up = torch.linalg.cross(self.right, self.forward)

        # tan(fov/2) = half-height / focal-length, assuming focal-length = 1.0
        self.half_h = torch.tan(torch.deg2rad(self.fov) / 2.0)

        self.aspect = self.width / self.height
        self.half_w = self.half_h * self.aspect

        # Compute pixel area in world space (for solid angle calculations))

        # [-1, 1] x [-1, 1] image plane at unit distance has area = 4.0 * aspect
        self.pixel_area = 4.0 * self.aspect / (self.width * self.height)

        # Precompute ray origins for each pixel (for efficiency)
        self.origins = self.pos.view(1, 1, 3).expand(self.height, self.width, 3).contiguous()
        self.res = (self.width, self.height)

    def set_resolution(self, width, height=None):
        if height is None and isinstance(width, (tuple, list)):
            width, height = width

        # Update camera resolution and recompute pixel area and ray origins
        self.width, self.height = int(width), int(height or width)
        self.look_at(self.pos, self.target)

    def sample(self, count=None):
        """Generate jittered primary rays over the full sensor."""
        h, w = self.height, self.width

        # Compute pixel width and height in world space
        pw = 2.0 * self.half_w / w
        ph = 2.0 * self.half_h / h

        # generate index grids for pixel centers
        iy = torch.arange(h, device=self.device)
        ix = torch.arange(w, device=self.device)

        # create meshgrid of pixel centers in world space
        gy, gx = torch.meshgrid(
            (1.0 - 2.0 * (iy + 0.5) / h) * self.half_h,
            (2.0 * (ix + 0.5) / w - 1.0) * self.half_w,
            indexing='ij')

        # jitter the pixel centers by adding random offsets within each pixel
        shape = (h, w) if count is None else (count, h, w)
        gx = gx + (torch.rand(shape, device=self.device) - 0.5) * pw
        gy = gy + (torch.rand(shape, device=self.device) - 0.5) * ph

        # Compute ray directions in world space and normalize them
        dirs = gx.unsqueeze(-1) * self.right + gy.unsqueeze(-1) * self.cam_up + self.forward
        dirs = F.normalize(dirs, dim=-1)

        # Compute ray origins, expanding them if multiple samples are requested
        o = self.origins if count is None else self.origins.unsqueeze(0).expand(count, -1, -1, -1)
        return Ray(o, dirs)

    def sample_gaussian(self, count=None, sigma=0.5, truncation=4.0):
        """Generate rays from a Gaussian pixel filter truncated at `truncation` standard deviations."""
        h, w = self.height, self.width

        # generate index grids for pixel centers
        iy = torch.arange(h, device=self.device)
        ix = torch.arange(w, device=self.device)

        # compute pixel centers in world space
        gy, gx = torch.meshgrid(
            (1.0 - 2.0 * (iy + 0.5) / h) * self.half_h,
            (2.0 * (ix + 0.5) / w - 1.0) * self.half_w,
            indexing='ij',
        )

        # jitter the pixel centers by sampling from a truncated Gaussian distribution
        shape = (h, w) if count is None else (count, h, w)
        uniform_radius = torch.rand(shape, device=self.device)
        uniform_angle = torch.rand(shape, device=self.device)

        # Compute the radius and angle for the Gaussian distribution, ensuring truncation at the specified number of standard deviations
        radial_mass = 1.0 - torch.exp(torch.as_tensor(-0.5 * truncation ** 2, device=self.device))
        radius = sigma * torch.sqrt(-2.0 * torch.log1p(-uniform_radius * radial_mass))
        angle = 2.0 * torch.pi * uniform_angle

        # Compute the jittered pixel centers in world space using polar coordinates
        gx = gx + radius * torch.cos(angle) * (2.0 * self.half_w / w)
        gy = gy + radius * torch.sin(angle) * (2.0 * self.half_h / h)

        # Compute ray directions in world space and normalize them
        dirs = gx.unsqueeze(-1) * self.right + gy.unsqueeze(-1) * self.cam_up + self.forward
        dirs = F.normalize(dirs, dim=-1)

        # Compute ray origins, expanding them if multiple samples are requested
        origins = self.origins if count is None else self.origins.unsqueeze(0).expand(count, -1, -1, -1)
        return Ray(origins, dirs)

    def gaussian_solid_angle_pdf(self, dirs, sigma=0.5, truncation=4.0):
        h, w = self.height, self.width

        pw = 2.0 * self.half_w / w
        ph = 2.0 * self.half_h / h

        # Generate index grids for pixel centers
        iy = torch.arange(h, device=dirs.device, dtype=dirs.dtype)
        ix = torch.arange(w, device=dirs.device, dtype=dirs.dtype)

        # Compute pixel centers in world space
        cy, cx = torch.meshgrid(
            (1.0 - 2.0 * (iy + 0.5) / h) * self.half_h,
            (2.0 * (ix + 0.5) / w - 1.0) * self.half_w,
            indexing='ij',
        )

        while cx.ndim < dirs.ndim - 1:
            cx = cx.unsqueeze(0)
            cy = cy.unsqueeze(0)

        # Compute the z, x, and y coordinates of the ray directions in the camera's coordinate system
        z = (dirs * self.forward).sum(dim=-1, keepdim=True)
        x = (dirs * self.right).sum(dim=-1, keepdim=True) / z
        y = (dirs * self.cam_up).sum(dim=-1, keepdim=True) / z

        # Compute the squared distance from the pixel center in normalized device coordinates
        dx = (x.squeeze(-1) - cx) / pw
        dy = (y.squeeze(-1) - cy) / ph
        r_sq = dx.square() + dy.square()

        # Compute the PDF of the Gaussian distribution in solid angle space, taking into account the truncation and normalization
        sigma_t = torch.as_tensor(sigma, device=dirs.device, dtype=dirs.dtype)
        truncation_t = torch.as_tensor(truncation, device=dirs.device, dtype=dirs.dtype)
        radial_mass = -torch.expm1(-0.5 * truncation_t.square())

        plane_pdf = torch.exp(-0.5 * r_sq / sigma_t.square())
        plane_pdf = plane_pdf / (2.0 * torch.pi * sigma_t.square() * pw * ph * radial_mass)

        # du dv / dω for a pinhole image plane at unit distance.
        solid_angle_pdf = plane_pdf / z.squeeze(-1).abs().pow(3)
        inside = (z.squeeze(-1) > 0.0) & (r_sq <= truncation_t.square())
        return torch.where(inside.unsqueeze(-1), solid_angle_pdf.unsqueeze(-1), torch.zeros_like(z))

    def world_to_ndc(self, p):
        """World points → NDC (u,v) + depth z."""
        # move camera to origin and rotate to align with camera axes
        rel = p - self.pos

        xc = (rel * self.right).sum(-1)
        yc = (rel * self.cam_up).sum(-1)
        zc = (rel * self.forward).sum(-1)

        # Convert to normalized device coordinates (NDC) in the range [-1, 1] for both x and y axes
        denom = (zc + 1e-8) * self.half_h
        return torch.stack((xc / denom, yc / denom), dim=-1), zc

    def _ndc_to_col_row(self, ndc):
        """NDC (u,v) -> continuous pixel (col, row)."""
        col = (ndc[..., 0] / self.aspect + 1) * 0.5 * self.width
        row = (1 - ndc[..., 1]) * 0.5 * self.height
        return col, row

    def ndc_to_ray(self, ndc):
        """NDC (u,v) -> world rays."""
        # Compute ray directions in world space based on normalized device coordinates (NDC) and camera parameters
        dirs = ndc[..., :1] * self.half_h * self.right + ndc[..., 1:] * self.half_h * self.cam_up + self.forward
        return Ray(self.pos.expand_as(dirs), F.normalize(dirs, dim=-1))

    def ndc_to_pixel(self, ndc):
        """NDC (u,v) -> integer pixel (row, col) + in-frame mask."""
        col, row = self._ndc_to_col_row(ndc)
        col, row = col.floor().long(), row.floor().long()
        inside = (row >= 0) & (row < self.height) & (col >= 0) & (col < self.width)
        return row.clamp(0, self.height - 1), col.clamp(0, self.width - 1), inside

    def world_to_pixel(self, p):
        """World points -> continuous pixel (col, row) + depth z."""
        ndc, zc = self.world_to_ndc(p)
        col, row = self._ndc_to_col_row(ndc)
        return torch.stack((col, row), dim=-1), zc

    def pixel_to_ray(self, px):
        """Pixel (col, row) -> world rays."""
        u = (2.0 * px[..., 0] / self.width - 1.0) * self.aspect
        v = 1.0 - 2.0 * px[..., 1] / self.height
        return self.ndc_to_ray(torch.stack((u, v), dim=-1))

    def project(self, p):
        return self.world_to_ndc(p)

    def ray(self, ndc):
        return self.ndc_to_ray(ndc)

    def pixel(self, ndc):
        return self.ndc_to_pixel(ndc)
