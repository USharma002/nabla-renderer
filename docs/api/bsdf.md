# BSDFs API

## *class* diff_render.bsdf.**BSDF**(bsdf_type, albedo, roughness, ior) <span class="src">bsdf.py</span> { #api-BSDF .api data-toc-label="BSDF" }

Materials of a set of hit points, for directions in world space. See [BSDFs](../bsdfs/index.md).

*field* **albedo, roughness, ior** : Tensor
:   Parameters. The roughness is 1 for diffuse surfaces and 0 for glass.

*field* **is_metallic, is_dirac** : (..., 1) bool
:   Masks of metallic and glass hits

**sample**(wo, n) → (wi, f, pdf)
:   Samples a direction. `wi` and `pdf` are detached, except that `wi` keeps its gradient for glass.

    - **Parameter** `wo` ((..., 3)): Direction towards the camera
    - **Parameter** `n` ((..., 3)): Shading normal

**eval**(wo, n, wi) → (..., 3)
:   BSDF value times cosine; 0 for glass

**pdf**(wo, n, wi) → (..., 1)
:   Solid angle density of `sample`; 0 for glass

## *enum* diff_render.bsdf.**BSDFType** <span class="src">bsdf.py</span> { #api-BSDFType .api data-toc-label="BSDFType" }

`DIFFUSE`, `METALLIC` or `DIELECTRIC`.

## **BSDF functions** <span class="src">bsdf.py</span> { #api-functions .api data-toc-label="BSDF functions" }

The models behind `BSDF`. Directions are in the local frame, where the normal is +z. `u` holds two uniform random numbers.

**diffuse_sample**(u) → (..., 3)
:   Uniform direction on the hemisphere

**diffuse_eval**(albedo, wi) → (..., 3)
:   Lambertian value times cosine

**diffuse_pdf**(wi) → (..., 1)
:   1 / 2π above the surface

**ggx_sample**(wo, roughness, u) → (..., 3)
:   Samples a facet normal and reflects `wo` about it

**ggx_eval**(albedo, roughness, wo, wi) → (..., 3)
:   Microfacet value times cosine

**ggx_pdf**(roughness, wo, wi) → (..., 1)
:   Density of `ggx_sample`

**ggx_ndf**(h, alpha2) → (..., 1)
:   GGX distribution of the facet normal `h`

**dielectric_sample**(albedo, ior, wo, u) → (wi, weight)
:   Reflects or refracts
