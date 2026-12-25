# Reparameterization

## Description

Loubet et al. (2019) remove the problem of [moving silhouettes](index.md) with a change of variables: rotate the rays along with the silhouette. Seen from the rotated rays the silhouette stands still, and autodiff works again.

$$
\int_{\mathbb{S}^2} f(\boldsymbol{\omega}, \boldsymbol{\pi})\,\mathrm{d}\boldsymbol{\omega} = \int_{\mathbb{S}^2} f(R(\boldsymbol{\pi})\,\boldsymbol{\omega},\ \boldsymbol{\pi})\,\mathrm{d}\boldsymbol{\omega}.
$$

\(R\) is a rotation whose value is the identity, so the image does not change. Only its derivative matters: it turns a ray at the speed of the silhouette. A rotation preserves area, so no Jacobian is needed. The post starts [from a 1D example](https://usharma002.github.io/posts/intro-to-differentiable-rendering/#1d-example).

<figure class="paper">
<img alt="A moving edge, edge samples, and samples that move with the edge" src="../images/post/reparam_discontinuity.svg"/>
<figcaption>(a) An edge moves through the integrand. (b) Edge sampling puts samples on it. (c) Reparameterization moves all samples along with it. Image by <a href="#references">Loubet et al.</a></figcaption>
</figure>

## Finding the rotation

For every ray, `num_probes` extra rays in a narrow cone around it look for a silhouette:

1. Take the closest hit, and the closest hit on a different mesh.
2. Estimate a point on the silhouette between the two from their tangent planes (`silhouette_point`).
3. Build the rotation from the current direction of that point to the direction in which it moves.

If only one mesh is found, the rotation follows its surface. For the current direction \(\boldsymbol{\omega}_a\) and the moving one \(\boldsymbol{\omega}_b\), the rotation is

$$
R = \alpha I + [\boldsymbol{\beta}]_\times + \frac{\boldsymbol{\beta}\boldsymbol{\beta}^T}{1 + \alpha}, \qquad \alpha = \boldsymbol{\omega}_a \cdot \boldsymbol{\omega}_b, \qquad \boldsymbol{\beta} = \boldsymbol{\omega}_a \times \boldsymbol{\omega}_b.
$$

Unlike Rodrigues' formula it has no division by 0 where the two are equal, which is always the case here.

<figure class="paper">
<img alt="Two surface points and their tangent planes in four configurations" src="../images/post/reparam_occlusion.svg"/>
<figcaption>Step 2. The tangent planes at two hits show whether one surface hides the other (a, b) or the two intersect (c, d). Image by <a href="#references">Loubet et al.</a></figcaption>
</figure>

At rough surfaces, the sampled direction is also spread out by a narrow von Mises–Fisher kernel, which gives the bundle of rays that is rotated. `hemisphere_correction` accounts for the part of the kernel below the surface.

## Parameters

| Name | Default | Meaning |
|---|---|---|
| `num_probes` | 4 | Rays per estimated rotation, including the ray itself |
| `kappa` | 1000 | Concentration of the cone. Larger is narrower. |
| `roughness_threshold` | 0.15 | Below it, directions are not spread out |
| `pixel_filter_sigma` | 0.5 | Width of the [Gaussian pixel filter](../features/camera.md) |

Use it like the [path tracer](path.md):

```python
integrator = ReparamPathTracer(max_depth=3, num_samples=16)
image = integrator.sample(scene, camera)
```

## Limitations

- **Bias.** One rotation per bundle is exact only if everything inside it moves the same way. In the [test](../guides/checking-gradients.md) with a moving sphere, the gradient is about 15% too large.
- A mesh that occludes itself is not detected, since the second hit has to be on another mesh.
- The control variates of the paper, which reduce noise, are not implemented.
- Memory grows as with [autodiff](path.md#memory), and there are `num_probes` extra rays per segment.

## Files

- `diff_render/reparam.py`
- `diff_render/vmf.py`

## API

[`ReparamPathTracer`](../api/integrators.md#api-ReparamPathTracer). All entries: [Integrators API](../api/integrators.md).

## Renders

<figure>
<div class="compare pale">
<img alt="Reparameterization" src="../images/boundary_reparam_jvp.jpg"/>
<img alt="Finite differences" src="../images/boundary_fd_grad.jpg"/>
</div>
<figcaption>Derivative of the image as the teapot moves to the right, with 1024 samples per pixel. Red pixels get brighter. Measurements: <a href="../guides/checking-gradients.html">Checking gradients</a>.</figcaption>
</figure>

## References

G. Loubet, N. Holzschuch, W. Jakob. [Reparameterizing Discontinuous Integrands for Differentiable Rendering](https://rgl.epfl.ch/publications/Loubet2019Reparameterizing). ACM Transactions on Graphics 38(6), 2019.
