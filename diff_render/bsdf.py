import math
import enum
import numpy as np
import torch

from .frame import Frame
from .utils import normalize

# Enum for different types of BSDF
class BSDFType(enum.IntEnum):
    DIFFUSE = 0
    METALLIC = 1
    DIELECTRIC = 2

_HEMISPHERE_TABLES = {}

def _hemisphere_table(kappa: float, size: int = 4097, order: int = 128) -> torch.Tensor:
    key = (float(kappa), size, order)
    
    if key in _HEMISPHERE_TABLES:
        return _HEMISPHERE_TABLES[key]

    # Use Gauss-Legendre quadrature to compute the integral of the von Mises-Fisher distribution over the hemisphere
    nodes, weights = np.polynomial.legendre.leggauss(order)
    t = torch.from_numpy((nodes + 1.0) * 0.5)
    quadrature_weights = torch.from_numpy(weights * 0.5)

    # Compute the von Mises-Fisher distribution over the hemisphere
    cos_alpha = torch.linspace(-1.0, 1.0, size, dtype=torch.float64).unsqueeze(-1)
    sin_alpha = torch.sqrt(torch.clamp(1.0 - cos_alpha ** 2, min=0.0))
    sin_theta = torch.sqrt(torch.clamp(1.0 - t ** 2, min=0.0)).unsqueeze(0)
    t = t.unsqueeze(0)

    # Compute the integrand for the von Mises-Fisher distribution
    bessel_arg = kappa * sin_alpha * sin_theta
    exponent = kappa * (cos_alpha * t - 1.0) + bessel_arg.abs()
    integrand = torch.exp(exponent) * torch.special.i0e(bessel_arg)

    # Compute the normalization constant for the von Mises-Fisher distribution
    norm = kappa / (2.0 * math.pi * -math.expm1(-2.0 * kappa))
    table = 2.0 * math.pi * norm * (integrand * quadrature_weights).sum(-1)
    table[size // 2] = 0.5

    # Store the computed table in the cache and return it
    _HEMISPHERE_TABLES[key] = table
    return table


def hemisphere_correction(normal: torch.Tensor, dir_sample: torch.Tensor, kappa: float = 1000.0) -> torch.Tensor:
    table = _hemisphere_table(float(kappa)).to(normal.device, normal.dtype)
    cos_theta = (normal * dir_sample).sum(-1, keepdim=True).clamp(-1.0, 1.0)

    position = (cos_theta + 1.0) * 0.5 * (table.shape[0] - 1)
    lower = position.floor().long()
    upper = (lower + 1).clamp(max=table.shape[0] - 1)
    fraction = position - lower.to(position.dtype)

    correction = table[lower] * (1.0 - fraction) + table[upper] * fraction
    return correction.clamp(min=torch.finfo(normal.dtype).tiny, max=1.0)


# Base class for Bidirectional Scattering Distribution Function (BSDF)
class BSDF:
    def sample(self, wo: torch.Tensor, rand_uv: torch.Tensor = None):
        """
        Sample the direction wi given the local outgoing direction wo.
        Returns the sampled local direction wi, the BSDF value f, and the PDF value p.
        """
        raise NotImplementedError

    def eval(self, wo: torch.Tensor, wi: torch.Tensor):
        """
        Evaluate the BSDF value f given the local outgoing direction wo and incoming direction wi.
        """
        raise NotImplementedError

    def pdf(self, wo: torch.Tensor, wi: torch.Tensor):
        """
        Evaluate the PDF value p given the local outgoing direction wo and incoming direction wi.
        """
        raise NotImplementedError


class DiffuseBSDF(BSDF):
    def __init__(self, albedo: torch.Tensor, device=None):
        self.albedo = albedo
        self.device = device

    def sample(self, wo: torch.Tensor, rand_uv: torch.Tensor = None):
        if rand_uv is None:
            rand_uv = torch.rand_like(wo[..., :2])
            
        # Map 2D uniform random variables to a uniform hemisphere distribution
        # to correctly match the 1 / (2 * PI) PDF evaluation
        u1 = rand_uv[..., 0:1]
        u2 = rand_uv[..., 1:2]

        z = u1
        sin_theta = torch.sqrt(torch.clamp(1.0 - z**2, min=0.0))
        phi = 2.0 * math.pi * u2

        x = sin_theta * torch.cos(phi)
        y = sin_theta * torch.sin(phi)
        
        wi = torch.cat((x, y, z), dim=-1)

        return wi, self.eval(wo, wi), self.pdf(wo, wi)

    def eval(self, wo: torch.Tensor, wi: torch.Tensor):
        # Evaluate the Lambertian reflectance model
        cos_theta = wi[..., 2:3].clamp(min=0.0)
        return self.albedo / math.pi * cos_theta

    def pdf(self, wo: torch.Tensor, wi: torch.Tensor):
        # Evaluate the PDF for sampling a direction in the hemisphere (1 / 2 PI)
        cos_theta = wi[..., 2:3]
        return torch.where(
            cos_theta > 0,
            torch.full_like(cos_theta, 1.0 / (2.0 * math.pi)),
            torch.zeros_like(cos_theta),
        )


class MetallicBSDF(BSDF):
    """Cook-Torrance microfacet specular BRDF with GGX distribution and Smith masking-shadowing."""

    def __init__(self, albedo: torch.Tensor, roughness: torch.Tensor, device=None):
        self.albedo = albedo
        self.roughness = roughness
        self.device = device

    def _alpha2(self, wo: torch.Tensor) -> torch.Tensor:
        alpha = torch.clamp(self.roughness ** 2, min=1e-4, max=1.0)
        while alpha.ndim < wo.ndim:
            alpha = alpha.unsqueeze(-1)
        return alpha ** 2

    def sample(self, wo: torch.Tensor, rand_uv: torch.Tensor = None):
        if rand_uv is None:
            rand_uv = torch.rand_like(wo[..., :2])

        alpha2 = self._alpha2(wo)

        u1 = rand_uv[..., 0:1].clamp(1e-5, 1.0 - 1e-5)
        u2 = rand_uv[..., 1:2]

        # Sample microfacet normal h from GGX distribution
        cos_theta_h = torch.sqrt((1.0 - u1) / (u1 * (alpha2 - 1.0) + 1.0)).clamp(0.0, 1.0)
        sin_theta_h = torch.sqrt(torch.clamp(1.0 - cos_theta_h ** 2, min=0.0))
        phi_h = 2.0 * math.pi * u2

        h = torch.cat((sin_theta_h * torch.cos(phi_h), sin_theta_h * torch.sin(phi_h), cos_theta_h), dim=-1)

        # Reflect outgoing direction wo across microfacet normal h
        cos_d = (wo * h).sum(dim=-1, keepdim=True).clamp(min=0.0)
        wi = normalize(2.0 * cos_d * h - wo)

        return wi, self.eval(wo, wi), self.pdf(wo, wi)

    def eval(self, wo: torch.Tensor, wi: torch.Tensor):
        alpha2 = self._alpha2(wo)

        cos_o = wo[..., 2:3]
        cos_i = wi[..., 2:3]

        h = normalize(wo + wi)
        cos_h = h[..., 2:3].clamp(min=0.0)
        cos_d = (wo * h).sum(dim=-1, keepdim=True).clamp(min=0.0)

        # GGX (Trowbridge-Reitz) Normal Distribution Function D(h)
        denom_d = math.pi * (cos_h ** 2 * (alpha2 - 1.0) + 1.0) ** 2
        D = alpha2 / denom_d.clamp_min(1e-8)

        # Schlick Fresnel approximation for conductor
        albedo = self.albedo
        while albedo.ndim < wo.ndim:
            albedo = albedo.unsqueeze(-2)
        F = albedo + (1.0 - albedo) * (1.0 - cos_d) ** 5

        # Height-correlated Smith masking-shadowing G2
        safe_cos_o = cos_o.clamp_min(0.0)
        safe_cos_i = cos_i.clamp_min(0.0)
        vis = 0.5 / (
            safe_cos_i * torch.sqrt(alpha2 + (1.0 - alpha2) * safe_cos_o ** 2)
            + safe_cos_o * torch.sqrt(alpha2 + (1.0 - alpha2) * safe_cos_i ** 2)
        ).clamp_min(1e-8)

        f_cos = D * F * (vis * safe_cos_i)

        valid = (cos_o > 1e-5) & (cos_i > 1e-5) & (cos_d > 1e-5) & (cos_h > 1e-5)
        return torch.where(valid, f_cos, torch.zeros_like(f_cos))

    def pdf(self, wo: torch.Tensor, wi: torch.Tensor):
        alpha2 = self._alpha2(wo)

        cos_o = wo[..., 2:3]
        cos_i = wi[..., 2:3]

        h = normalize(wo + wi)
        cos_h = h[..., 2:3].clamp(min=0.0)
        cos_d = (wo * h).sum(dim=-1, keepdim=True).clamp(min=0.0)

        denom_d = math.pi * (cos_h ** 2 * (alpha2 - 1.0) + 1.0) ** 2
        D = alpha2 / denom_d.clamp_min(1e-8)

        pdf_val = (D * cos_h) / (4.0 * cos_d.clamp_min(1e-8))

        valid = (cos_o > 1e-5) & (cos_i > 1e-5) & (cos_d > 1e-5) & (cos_h > 1e-5)
        return torch.where(valid, pdf_val, torch.zeros_like(pdf_val))


class MirrorBSDF(BSDF):
    def __init__(self, albedo: torch.Tensor, device=None):
        self.albedo = albedo
        self.device = device

    def sample(self, wo: torch.Tensor, rand_uv: torch.Tensor = None):
        # reflect the outgoing direction wo to get the incoming direction wi
        wi = normalize(torch.stack((-wo[..., 0], -wo[..., 1], wo[..., 2]), dim=-1))
        return wi, self.albedo, torch.ones_like(wi[..., :1])

    def eval(self, wo: torch.Tensor, wi: torch.Tensor):
        # Evaluate the BSDF value for a perfect mirror reflection
        return torch.zeros_like(self.albedo)

    def pdf(self, wo: torch.Tensor, wi: torch.Tensor):
        # dirac delta function, the probability of sampling the exact reflection direction is zero
        return torch.zeros_like(wo[..., :1])


class DielectricBSDF(BSDF):
    def __init__(self, albedo: torch.Tensor, ior: torch.Tensor, device=None):
        self.albedo = albedo
        self.ior = ior
        self.device = device

    def sample(self, wo: torch.Tensor, rand_uv: torch.Tensor = None):
        if rand_uv is None:
            rand_uv = torch.rand_like(wo[..., :2])
            
        cos_i = wo[..., 2:3]
        entering = cos_i > 0

        eta_i = torch.ones_like(self.ior.unsqueeze(-1))
        eta_t = self.ior.unsqueeze(-1)
        eta = torch.where(entering, eta_i / eta_t, eta_t / eta_i)

        n_z = torch.where(entering, torch.ones_like(cos_i), -torch.ones_like(cos_i))
        cos_i = cos_i.abs()

        r0 = ((eta_i - eta_t) / (eta_i + eta_t)) ** 2
        fresnel = r0 + (1.0 - r0) * (1.0 - cos_i) ** 5

        sin2_t = eta ** 2 * (1.0 - cos_i ** 2)
        tir = sin2_t >= 1.0
        cos_t = torch.sqrt(torch.clamp(1.0 - sin2_t, min=0.0))

        refract = normalize(torch.cat((
            -eta * wo[..., 0:2],
            -eta * wo[..., 2:3] + (eta * cos_i - cos_t) * n_z,
        ), dim=-1))

        reflect = torch.stack((-wo[..., 0], -wo[..., 1], wo[..., 2]), dim=-1)

        # APPENDIX A: Correcting Non-Differentiable Sampling Procedures
        # Branch using the detached probability to avoid non-differentiable operations
        fresnel_0 = fresnel.detach()
        reflect_sample = (rand_uv[..., 0:1] < fresnel_0) | tir

        wi = torch.where(reflect_sample, reflect, refract)

        # Multiply the path by the differentiable weight f(θ) / f(θ_0)
        weight = torch.where(reflect_sample, 
                             fresnel / fresnel_0.clamp(min=1e-6), 
                             (1.0 - fresnel) / (1.0 - fresnel_0).clamp(min=1e-6))
        weight = torch.where(tir, torch.ones_like(weight), weight)

        # For Dirac BSDFs, we return the path weight as the BSDF value (with pdf=1.0)
        pdf = torch.ones_like(weight)

        return wi, self.albedo * weight, pdf

    def eval(self, wo: torch.Tensor, wi: torch.Tensor):
        return torch.zeros_like(self.albedo)

    def pdf(self, wo: torch.Tensor, wi: torch.Tensor):
        return torch.zeros_like(wo[..., :1])


class CompositeBSDF:
    """
    Acts as a world-space material orchestrator multiplexing between instances
    of local-space Base BSDFs. 
    """
    def __init__(self, bsdf_type: torch.Tensor, albedo: torch.Tensor, roughness: torch.Tensor, ior: torch.Tensor = None):
        self.bsdf_type = bsdf_type
        
        self.diffuse = DiffuseBSDF(albedo)
        self.metallic = MetallicBSDF(albedo, roughness)
        self.dielectric = DielectricBSDF(albedo, ior if ior is not None else torch.ones_like(roughness))

    @property
    def roughness(self) -> torch.Tensor:
        """Per-pixel roughness: metallic roughness for metallic surfaces, 0.0 for dielectrics/mirrors, 1.0 for diffuse."""
        is_m = self.bsdf_type == BSDFType.METALLIC
        is_d = self.bsdf_type == BSDFType.DIFFUSE
        # Diffuse is fully rough (1.0). Metallic uses its own roughness. Dielectric and Mirror are perfectly smooth (0.0).
        return torch.where(
            is_m, self.metallic.roughness,
            torch.where(is_d, torch.ones_like(self.metallic.roughness), torch.zeros_like(self.metallic.roughness))
        )
        
    @property
    def is_dirac(self) -> torch.Tensor:
        """Returns True for purely specular Dirac BSDFs (Dielectric and Mirror)."""
        # CompositeBSDF currently supports Dielectric as its only Dirac delta BSDF.
        return (self.bsdf_type == BSDFType.DIELECTRIC).unsqueeze(-1)
        
    def _frames(self, wo: torch.Tensor, normal: torch.Tensor):
        normal = normalize(normal)
        # Determine the oriented normal based on the outgoing direction
        oriented = torch.where((normal * wo).sum(-1, keepdim=True) >= 0, normal, -normal)

        return Frame(oriented), Frame(normal)

    def sample(self, wo: torch.Tensor, normal: torch.Tensor, rand_uv: torch.Tensor = None):
        frame, dielectric_frame = self._frames(wo, normal)

        # Convert world-space directions to local-space for each BSDF
        wo_local = frame.to_local(wo)
        wo_dielectric = dielectric_frame.to_local(wo)

        if rand_uv is None:
            rand_uv = torch.rand_like(wo_local[..., :2])

        # Sample each BSDF and combine based on material properties
        wi_d, f_d, p_d = self.diffuse.sample(wo_local, rand_uv)
        wi_m, f_m, p_m = self.metallic.sample(wo_local, rand_uv)
        wi_r, f_r, p_r = self.dielectric.sample(wo_dielectric, rand_uv)

        is_m = (self.bsdf_type == BSDFType.METALLIC).unsqueeze(-1)
        is_d = (self.bsdf_type == BSDFType.DIELECTRIC).unsqueeze(-1)

        # Select the appropriate sampled direction, BSDF value, and PDF based on material properties
        wi = torch.where(
            is_m,
            frame.to_world(wi_m),
            torch.where(is_d, dielectric_frame.to_world(wi_r), frame.to_world(wi_d)),
        )
        f = torch.where(is_m, f_m, torch.where(is_d, f_r, f_d))
        pdf = torch.where(is_m, p_m, torch.where(is_d, p_r, p_d))

        # Return the sampled world-space direction, BSDF value, and PDF value
        return wi, torch.nan_to_num(f), torch.nan_to_num(pdf)

    def eval(self, wo: torch.Tensor, normal: torch.Tensor, wi: torch.Tensor):
        frame, dielectric_frame = self._frames(wo, normal)

        # Convert world-space directions to local-space for each BSDF
        wo_local = frame.to_local(wo)
        wi_local = frame.to_local(wi)

        # Convert world-space directions to local-space for the dielectric BSDF
        wo_dielectric = dielectric_frame.to_local(wo)
        wi_dielectric = dielectric_frame.to_local(wi)

        is_m = (self.bsdf_type == BSDFType.METALLIC).unsqueeze(-1)
        is_d = (self.bsdf_type == BSDFType.DIELECTRIC).unsqueeze(-1)

        # Evaluate the BSDFs for each type and combine based on material properties
        f_d = self.diffuse.eval(wo_local, wi_local)
        f_m = self.metallic.eval(wo_local, wi_local)
        f_r = self.dielectric.eval(wo_dielectric, wi_dielectric)

        value = torch.where(is_m, f_m, torch.where(is_d, f_r, f_d))
        return torch.nan_to_num(value)

    def pdf(self, wo: torch.Tensor, normal: torch.Tensor, wi: torch.Tensor):
        frame, dielectric_frame = self._frames(wo, normal)

        # Convert world-space directions to local-space for each BSDF
        wo_local = frame.to_local(wo)
        wi_local = frame.to_local(wi)

        # Convert world-space directions to local-space for the dielectric BSDF
        wo_dielectric = dielectric_frame.to_local(wo)
        wi_dielectric = dielectric_frame.to_local(wi)

        is_m = (self.bsdf_type == BSDFType.METALLIC).unsqueeze(-1)
        is_d = (self.bsdf_type == BSDFType.DIELECTRIC).unsqueeze(-1)

        # Evaluate the PDFs for each type and combine based on material properties
        p_d = self.diffuse.pdf(wo_local, wi_local)
        p_m = self.metallic.pdf(wo_local, wi_local)
        p_r = self.dielectric.pdf(wo_dielectric, wi_dielectric)

        value = torch.where(is_m, p_m, torch.where(is_d, p_r, p_d))
        return torch.nan_to_num(value)