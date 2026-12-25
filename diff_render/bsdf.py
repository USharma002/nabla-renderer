import enum
import math

import torch

from .frame import Frame
from .utils import dot, normalize


class BSDFType(enum.IntEnum):
    DIFFUSE = 0
    METALLIC = 1
    DIELECTRIC = 2


# The functions below work in the local frame, where the normal is the z axis.
# All eval functions include the cosine term.


# Diffuse (Lambertian)

def diffuse_sample(u):
    """Sample the hemisphere uniformly."""
    z = u[..., 0:1]
    phi = 2.0 * math.pi * u[..., 1:2]
    sin_theta = torch.sqrt(1.0 - z ** 2)

    x = sin_theta * torch.cos(phi)
    y = sin_theta * torch.sin(phi)
    return torch.cat((x, y, z), dim=-1)


def diffuse_eval(albedo, wi):
    cos_theta = wi[..., 2:3].clamp(min=0.0)
    return albedo / math.pi * cos_theta


def diffuse_pdf(wi):
    cos_theta = wi[..., 2:3]
    return (cos_theta > 0.0) / (2.0 * math.pi)


# Metallic (GGX microfacets)

def ggx_alpha2(roughness):
    alpha = (roughness ** 2).clamp(min=1e-4)
    return alpha ** 2


def ggx_ndf(h, alpha2):
    """Distribution of microfacet normals h."""
    sin2 = dot(h[..., :2], h[..., :2])
    cos2 = h[..., 2:3] ** 2
    return alpha2 / (math.pi * (cos2 * alpha2 + sin2) ** 2)


def ggx_sample(wo, roughness, u):
    """Sample a microfacet normal h and reflect wo about it."""
    alpha2 = ggx_alpha2(roughness)
    u1 = u[..., 0:1].clamp(1e-5, 1.0 - 1e-5)
    phi = 2.0 * math.pi * u[..., 1:2]

    denom = u1 * (alpha2 - 1.0) + 1.0
    cos_theta = torch.sqrt((1.0 - u1) / denom)
    sin_theta = torch.sqrt(alpha2 * u1 / denom)

    x = sin_theta * torch.cos(phi)
    y = sin_theta * torch.sin(phi)
    h = torch.cat((x, y, cos_theta), dim=-1)

    wi = 2.0 * dot(wo, h).clamp(min=0.0) * h - wo
    return normalize(wi)


def mask_below_horizon(wo, wi):
    """Find pairs above the surface, and replace wi of the others to avoid NaN gradients."""
    valid = (wo[..., 2:3] > 1e-5) & (wi[..., 2:3] > 1e-5)
    normal = wi.new_tensor([0.0, 0.0, 1.0])
    return valid, torch.where(valid, wi, normal)


def ggx_eval(albedo, roughness, wo, wi):
    valid, wi = mask_below_horizon(wo, wi)

    alpha2 = ggx_alpha2(roughness)
    cos_o = wo[..., 2:3].clamp(min=1e-5)
    cos_i = wi[..., 2:3]
    h = normalize(wo + wi)

    # Normal distribution
    D = ggx_ndf(h, alpha2)

    # Fresnel (Schlick)
    cos_d = dot(wo, h).clamp(0.0, 1.0)
    F = albedo + (1.0 - albedo) * (1.0 - cos_d) ** 5

    # Smith masking-shadowing, divided by 4 * cos_o * cos_i
    lambda_o = cos_i * torch.sqrt(alpha2 + (1.0 - alpha2) * cos_o ** 2)
    lambda_i = cos_o * torch.sqrt(alpha2 + (1.0 - alpha2) * cos_i ** 2)
    V = 0.5 / (lambda_o + lambda_i)

    return torch.where(valid, D * F * V * cos_i, 0.0)


def ggx_pdf(roughness, wo, wi):
    valid, wi = mask_below_horizon(wo, wi)

    h = normalize(wo + wi)
    cos_h = h[..., 2:3]
    cos_d = dot(wo, h).clamp(min=1e-5)

    pdf = ggx_ndf(h, ggx_alpha2(roughness)) * cos_h / (4.0 * cos_d)
    return torch.where(valid, pdf, 0.0)


# Dielectric (smooth glass)

def dielectric_sample(albedo, ior, wo, u):
    """Reflect or refract. Returns wi and the weight f / pdf."""
    cos_o = wo[..., 2:3]
    entering = cos_o > 0.0
    side = torch.where(entering, 1.0, -1.0)
    eta = torch.where(entering, 1.0 / ior, ior)

    # Snell's law
    cos_i = cos_o.abs()
    sin2_t = eta ** 2 * (1.0 - cos_i ** 2)
    total_reflection = sin2_t >= 1.0
    cos_t = torch.sqrt(torch.where(total_reflection, 1.0, 1.0 - sin2_t))

    # Fresnel (Schlick)
    r0 = ((1.0 - ior) / (1.0 + ior)) ** 2
    fresnel = r0 + (1.0 - r0) * (1.0 - cos_i) ** 5
    fresnel = torch.where(total_reflection, 1.0, fresnel)

    reflected = torch.cat((-wo[..., :2], cos_o), dim=-1)
    refracted = torch.cat((-eta * wo[..., :2], -cos_t * side), dim=-1)
    refracted = normalize(refracted)

    # Choose one of the two. The weights are 1, but keep the gradient of the Fresnel term.
    p_reflect = fresnel.detach()
    reflect = u[..., 0:1] < p_reflect
    reflect_weight = fresnel / p_reflect.clamp(min=1e-6)
    refract_weight = (1.0 - fresnel) / (1.0 - p_reflect).clamp(min=1e-6)

    wi = torch.where(reflect, reflected, refracted)
    weight = torch.where(reflect, reflect_weight, refract_weight)
    return wi, albedo * weight


class BSDF:
    """BSDF of every hit point, for directions in world space."""

    def __init__(self, bsdf_type, albedo, roughness, ior):
        self.is_metallic = bsdf_type == BSDFType.METALLIC
        self.is_dirac = bsdf_type == BSDFType.DIELECTRIC
        self.albedo = albedo
        self.ior = ior

        # Diffuse surfaces are fully rough, glass is perfectly smooth
        other_roughness = torch.where(self.is_dirac, 0.0, 1.0)
        self.roughness = torch.where(self.is_metallic, roughness, other_roughness)

    def _frame(self, wo, n):
        # Diffuse and metallic surfaces are two-sided
        flip = (dot(wo, n) < 0.0) & ~self.is_dirac
        return Frame(torch.where(flip, -n, n))

    def sample(self, wo, n):
        """
        Sample an incoming direction. Returns wi, the BSDF value f and the pdf.

        wi and pdf are detached, except for glass, where wi depends on the parameters.
        """
        u = torch.rand_like(wo[..., :2])
        frame = self._frame(wo, n)
        wo_local = frame.to_local(wo)

        with torch.no_grad():
            wi_metallic = ggx_sample(wo_local, self.roughness, u)
            wi_diffuse = diffuse_sample(u)
            wi = frame.to_world(torch.where(self.is_metallic, wi_metallic, wi_diffuse))
            pdf = torch.where(self.is_dirac, 1.0, self.pdf(wo, n, wi))

        f = self.eval(wo, n, wi)

        if self.is_dirac.any():
            wi_glass, f_glass = dielectric_sample(self.albedo, self.ior, wo_local, u)
            wi = torch.where(self.is_dirac, frame.to_world(wi_glass), wi)
            f = torch.where(self.is_dirac, f_glass, f)

        return wi, f, pdf

    def eval(self, wo, n, wi):
        """BSDF value times cosine. Always 0 for glass."""
        frame = self._frame(wo, n)
        wo = frame.to_local(wo)
        wi = frame.to_local(wi)

        f_metallic = ggx_eval(self.albedo, self.roughness, wo, wi)
        f_diffuse = diffuse_eval(self.albedo, wi)

        f = torch.where(self.is_metallic, f_metallic, f_diffuse)
        return torch.where(self.is_dirac, 0.0, f)

    def pdf(self, wo, n, wi):
        """Density of sampling wi. Always 0 for glass."""
        frame = self._frame(wo, n)
        wo = frame.to_local(wo)
        wi = frame.to_local(wi)

        pdf_metallic = ggx_pdf(self.roughness, wo, wi)
        pdf_diffuse = diffuse_pdf(wi)

        pdf = torch.where(self.is_metallic, pdf_metallic, pdf_diffuse)
        return torch.where(self.is_dirac, 0.0, pdf)
