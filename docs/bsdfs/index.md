# BSDFs

## Description

A `BSDF` holds the material at every hit point. It has three functions, with directions in world space:

- `sample(wo, n)` draws \(\omega_i\) and returns it with the value \(f\) and the density \(p\),
- `eval(wo, n, wi)` returns \(f(\omega_o, \omega_i)\,\cos\theta_i\),
- `pdf(wo, n, wi)` returns the density of `sample`.

## Models

| Model | XML type | Summary |
|---|---|---|
| [Diffuse](diffuse.md) | `diffuse` | Matte surface |
| [Metallic](metallic.md) | `metallic` | Rough metal with GGX microfacets |
| [Dielectric](dielectric.md) | `dielectric` | Smooth glass |

Each page compares the model with Mitsuba 3. The mean brightness agrees to within 0.3%. Lights in Nabla emit from both sides, so the references are lit from both sides too.

## Detached sampling

The gradient treats the sampled direction as a constant. In

$$
\frac{f(\omega_i; \boldsymbol{\pi})}{p(\omega_i)},
$$

\(\omega_i\) and \(p\) are detached, and only \(f\) is differentiated with respect to the parameters \(\boldsymbol{\pi}\). This is unbiased, because the integral does not depend on how it is sampled. The directions of [glass](dielectric.md) keep their gradient, since they follow from the normal and the index of refraction.

## Reference

`diff_render/bsdf.py`, `diff_render/frame.py` · API: [`BSDF`](../api/bsdf.md#api-BSDF), [all entries](../api/bsdf.md)
