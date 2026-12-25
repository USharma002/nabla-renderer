# Integrators

## Description

An integrator estimates the image \(I(\boldsymbol{\pi})\) for scene parameters \(\boldsymbol{\pi}\), and its derivative. All of them trace the same kind of path and differ in how they differentiate it.

| Integrator | Class | Gradient |
|---|---|---|
| [Path tracer](path.md) | `PathTracer` | Autodiff through the whole path |
| [Path replay](prb.md) | `PRBPathTracer` | Replays each path and backpropagates one bounce at a time |
| [Radiative backpropagation](rb.md) | `RBPathTracer` | Traces separate paths that carry the derivative |
| [Reparameterization](reparam.md) | `ReparamPathTracer` | Autodiff, with rays that follow silhouettes |
| [Warped-area sampling](warp.md) | `WarpPathTracer` | Autodiff, with a warp that accounts for silhouettes |

Two problems separate them.

**Memory.** Autodiff records every operation of every path. Path replay and radiative backpropagation avoid this.

**Silhouettes.** A pixel is an integral over directions. If a parameter moves an object, the integrand jumps where the object's outline is, and the jump moves:

$$
\partial_{\boldsymbol{\pi}} \int f(\boldsymbol{\omega}, \boldsymbol{\pi})\,\mathrm{d}\boldsymbol{\omega} = \underbrace{\int \partial_{\boldsymbol{\pi}} f(\boldsymbol{\omega}, \boldsymbol{\pi})\,\mathrm{d}\boldsymbol{\omega}}_{\text{interior}} + \underbrace{\int_{\Gamma(\boldsymbol{\pi})} \Delta f\,\langle \partial_{\boldsymbol{\pi}}\boldsymbol{\omega}, \mathbf{n} \rangle\,\mathrm{d}\ell}_{\text{boundary}}.
$$

\(\Gamma\) are the silhouettes, \(\Delta f\) is the size of the jump and \(\langle \partial_{\boldsymbol{\pi}}\boldsymbol{\omega}, \mathbf{n} \rangle\) the speed of the outline. The post [derives this formula](https://usharma002.github.io/posts/intro-to-differentiable-rendering/#generalization-reynolds-transport-theorem-3d). The first three integrators only compute the interior term, so they are correct for materials, textures and lights. The last two include both terms.

<figure class="pair">
<div>
<img alt="Samples inside a pixel miss the edge of a moving triangle" src="../images/post/missed_boundary.svg"/>
<img alt="Samples placed on the edges of the triangles" src="../images/post/boundary_samples.svg"/>
</div>
<figcaption>The blue triangle moves inside a pixel. Left: every sample sees a constant colour, so its derivative is 0. Right: the change is on the edges.</figcaption>
</figure>

## Files

- `diff_render/path.py`
- `diff_render/prb.py`
- `diff_render/rb.py`
- `diff_render/reparam.py`
- `diff_render/warp.py`

## API

All entries: [Integrators API](../api/integrators.md). Which one to use: [Choosing an integrator](../guides/choosing.md).
