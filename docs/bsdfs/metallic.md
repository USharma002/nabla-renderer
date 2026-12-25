# Metallic

## Description

A rough metal is a surface of tiny mirrors whose normals \(\omega_h\) follow a distribution \(D\):

$$
f(\omega_o, \omega_i) = \frac{F(\omega_o \cdot \omega_h)\,D(\omega_h)\,G(\omega_o, \omega_i)}{4\cos\theta_o\cos\theta_i}, \qquad \omega_h = \frac{\omega_o + \omega_i}{\lVert\omega_o + \omega_i\rVert}.
$$

**Distribution.** GGX with \(\alpha = \max(r^2, 10^{-4})\) for a roughness \(r\):

$$
D(\omega_h) = \frac{\alpha^2}{\pi\left(\cos^2\theta_h\,(\alpha^2 - 1) + 1\right)^2}.
$$

**Fresnel term.** Schlick's approximation, with the albedo \(\rho\) as the reflectance at normal incidence:

$$
F(\omega_o \cdot \omega_h) = \rho + (1 - \rho)(1 - \omega_o \cdot \omega_h)^5.
$$

**Masking and shadowing.** Smith's height-correlated \(G\), combined with the denominator:

$$
\frac{G}{4\cos\theta_o\cos\theta_i} = \frac{1/2}{\cos\theta_i\sqrt{\alpha^2 + (1 - \alpha^2)\cos^2\theta_o} + \cos\theta_o\sqrt{\alpha^2 + (1 - \alpha^2)\cos^2\theta_i}}.
$$

Sampling draws \(\omega_h\) with density \(D(\omega_h)\cos\theta_h\) and reflects \(\omega_o\) about it, so that

$$
p(\omega_i) = \frac{D(\omega_h)\cos\theta_h}{4\,(\omega_o \cdot \omega_h)}.
$$

<figure class="diagram">
<svg class="dg" role="img" viewBox="0 0 520 212" aria-label="The normal of a tilted facet bisects the two directions.">
  <path class="hdr" d="M16 167 L62 149 L99 173 L132 157 L163 166 L193 141 L287 171.5 L329 146 L365 160 L409 138 L463 169 L504 155 V197 H16 Z"/>
  <path class="ln dash" d="M16 153 H504 M230 153 V15" marker-end="url(#dg-arrow)"/>
  <path class="acc" d="M193 141 L287 171.5"/>
  <path class="acc" d="M230 153 L272 24" marker-end="url(#dg-arrow-acc)"/>
  <g class="ln" marker-end="url(#dg-arrow)">
    <path d="M230 153 L153 30"/>
    <path d="M230 153 L393 87"/>
  </g>
  <circle cx="230" cy="153" r="3"/>
  <text class="m" x="132" y="27">ωₒ</text>
  <text class="m" x="400" y="87">ωᵢ</text>
  <text class="m" x="214" y="21">n</text>
  <text class="m" x="282" y="26">ωₕ</text>
  <text x="306" y="26">Facet normal</text>
</svg>
<figcaption>The facet that reflects \(\omega_o\) to \(\omega_i\) has the normal \(\omega_h\), halfway between the two.</figcaption>
</figure>

## Parameters

| Name | Default | Meaning |
|---|---|---|
| `albedo` | 0.85, 0.85, 0.9 | Reflectance at normal incidence. A `texture` replaces it. |
| `roughness` | 0.08 | \(r\), from 0 (mirror) to 1 |

## Renders

<div class="row">
<figure>
<div class="compare">
<img alt="Nabla" src="../images/bsdf_metallic_10_nabla.jpg"/>
<img alt="Mitsuba" src="../images/bsdf_metallic_10_ref.jpg"/>
</div>
<figcaption>Roughness 0.1</figcaption>
</figure>
<figure>
<div class="compare">
<img alt="Nabla" src="../images/bsdf_metallic_30_nabla.jpg"/>
<img alt="Mitsuba" src="../images/bsdf_metallic_30_ref.jpg"/>
</div>
<figcaption>Roughness 0.3</figcaption>
</figure>
<figure>
<div class="compare">
<img alt="Nabla" src="../images/bsdf_metallic_60_nabla.jpg"/>
<img alt="Mitsuba" src="../images/bsdf_metallic_60_ref.jpg"/>
</div>
<figcaption>Roughness 0.6</figcaption>
</figure>
</div>

## Reference

`diff_render/bsdf.py` (`ggx_*`) · API: [BSDF functions](../api/bsdf.md#api-functions)
