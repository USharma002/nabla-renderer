# Diffuse

## Description

An ideal matte surface scatters light equally in all directions:

$$
f(\omega_o, \omega_i) = \frac{\rho}{\pi},
$$

where \(\rho\) is the albedo. Directions are drawn uniformly from the hemisphere, with \(p(\omega_i) = 1 / 2\pi\).

## Parameters

| Name | Default | Meaning |
|---|---|---|
| `albedo` | 0.8 | \(\rho\), the fraction of light that is reflected. A `texture` replaces it. |

## Renders

<figure>
<div class="compare">
<img alt="Nabla" src="../images/bsdf_diffuse_nabla.jpg"/>
<img alt="Mitsuba 3" src="../images/bsdf_diffuse_ref.jpg"/>
</div>
<figcaption>Diffuse bunny in the Cornell box.</figcaption>
</figure>

## Reference

`diff_render/bsdf.py` (`diffuse_*`) · API: [BSDF functions](../api/bsdf.md#api-functions)
