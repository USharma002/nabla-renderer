# Dielectric

## Description

Smooth glass either reflects a ray or refracts it. The Fresnel term gives the fraction that is reflected, here with Schlick's approximation for the index of refraction \(\eta\):

$$
F = r_0 + (1 - r_0)(1 - \cos\theta_o)^5, \qquad r_0 = \left(\frac{1 - \eta}{1 + \eta}\right)^2.
$$

The refracted direction follows Snell's law, \(\sin\theta_t = \sin\theta_o / \eta\) when entering and \(\sin\theta_t = \eta\sin\theta_o\) when leaving. If no solution exists, all light is reflected.

Sampling reflects with probability \(F\) and refracts otherwise. The weight of the sample is then exactly the albedo. For the gradient, the probability is detached but the Fresnel term is not, which gives the weight

$$
\rho\,\frac{F}{\text{detach}(F)} \quad\text{or}\quad \rho\,\frac{1 - F}{1 - \text{detach}(F)}.
$$

## Parameters

| Name | Default | Meaning |
|---|---|---|
| `ior` | 1.5 | \(\eta\), relative to air |
| `albedo` | 1 | Tint, applied at every reflection and refraction |

!!! note
    Use the [path tracer](../integrators/path.md) to optimize `ior`. [Path replay](../integrators/prb.md) and [radiative backpropagation](../integrators/rb.md) miss how it bends the rest of the path.

## Renders

<figure>
<div class="compare">
<img alt="Nabla" src="../images/bsdf_dielectric_nabla.jpg"/>
<img alt="Mitsuba 3" src="../images/bsdf_dielectric_ref.jpg"/>
</div>
<figcaption>Glass with an index of refraction of 1.5.</figcaption>
</figure>

## Reference

`diff_render/bsdf.py` (`dielectric_sample`) · API: [BSDF functions](../api/bsdf.md#api-functions)
