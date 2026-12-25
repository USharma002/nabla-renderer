# Warped-area sampling

## Description

Bangaru et al. (2020) turn the integral along [silhouettes](index.md) back into an integral over all directions with the divergence theorem. This needs a vector field \(\mathcal{V}_{\boldsymbol{\pi}}(\boldsymbol{\omega})\) that is continuous and, on every silhouette, equals the silhouette's velocity. The complete derivative is then

$$
\begin{aligned}
\partial_{\boldsymbol{\pi}} \int f\,\mathrm{d}\boldsymbol{\omega} &= \int \Big( \partial_{\boldsymbol{\pi}} f + \nabla_{\boldsymbol{\omega}} \cdot (f\,\mathcal{V}_{\boldsymbol{\pi}}) \Big)\,\mathrm{d}\boldsymbol{\omega} \\
&= \int \Big( \partial_{\boldsymbol{\pi}} f + \nabla_{\boldsymbol{\omega}} f \cdot \mathcal{V}_{\boldsymbol{\pi}} + f\,\nabla_{\boldsymbol{\omega}} \cdot \mathcal{V}_{\boldsymbol{\pi}} \Big)\,\mathrm{d}\boldsymbol{\omega}.
\end{aligned}
$$

<figure class="paper">
<img alt="An integral along an edge becomes an integral over the area around it" src="../images/post/warp_formulation.svg"/>
<figcaption>The integral along the silhouette (left) equals an area integral of the warp field (top right). One rotation for all samples, as in reparameterization, only approximates it (bottom right). Image by <a href="#references">Bangaru et al.</a></figcaption>
</figure>

In the code, \(\mathcal{V}_{\boldsymbol{\pi}}\) is added to the ray direction and its divergence to the throughput. Both have the value 0 and only contribute derivatives, so autograd assembles the formula. The post explains [the conditions on the field](https://usharma002.github.io/posts/intro-to-differentiable-rendering/#validity-conditions-for-the-warp).

## The warp field

The velocity \(\mathcal{V}_{\boldsymbol{\pi}}^{\text{direct}}(\boldsymbol{\omega}')\) of the surface that a ray hits is easy to compute, but it jumps at silhouettes. A weighted average over nearby directions \(\boldsymbol{\omega}'\) is smooth:

$$
\mathcal{V}_{\boldsymbol{\pi}}(\boldsymbol{\omega}) = \frac{\int w(\boldsymbol{\omega}, \boldsymbol{\omega}')\,\mathcal{V}_{\boldsymbol{\pi}}^{\text{direct}}(\boldsymbol{\omega}')\,\mathrm{d}\boldsymbol{\omega}'}{\int w(\boldsymbol{\omega}, \boldsymbol{\omega}')\,\mathrm{d}\boldsymbol{\omega}'}, \qquad w(\boldsymbol{\omega}, \boldsymbol{\omega}') = \frac{1}{\left(\mathcal{D}(\boldsymbol{\omega}, \boldsymbol{\omega}') + \mathcal{B}(\boldsymbol{\omega}')\right)^{\gamma}}.
$$

- \(\mathcal{D} = e^{\kappa(1 - \langle\boldsymbol{\omega}, \boldsymbol{\omega}'\rangle)} - 1\) is the distance between the directions: 0 if they are equal.
- \(\mathcal{B}\) is the *boundary test*: 0 on silhouettes and positive elsewhere.

On a silhouette both terms go to 0 and the weight becomes infinite, so the average takes exactly the silhouette's velocity.

<figure class="paper">
<img alt="The direct warp field jumps, a Gaussian average misses the boundary value, the harmonic average keeps it" src="../images/post/warp_convolution.svg"/>
<figcaption>(a) The surface velocity is right at the silhouettes but jumps. (b) A Gaussian average is smooth but wrong there. (c) The weights above give both. Image by <a href="#references">Bangaru et al.</a></figcaption>
</figure>

The integrals are estimated with `num_probes` rays from a von Mises–Fisher distribution around \(\boldsymbol{\omega}\). A ratio of two estimates is biased, but the bias disappears as the number of probes grows. With `unbiased=True`, a random number of probes and a telescoping sum remove it, at the price of more noise.

## Differences from the paper

- **Boundary test.** The paper's test uses vertex normals, which makes it 0 everywhere on a flat quad. `BoundaryTest` uses the distance to the nearest silhouette edge, multiplied by \(\cos^2\theta\) with the interpolated normal, so that curved surfaces also approach 0 where they turn away.
- **Falloff.** The paper uses \(\gamma = 1\). The default here is 3, which was more accurate on triangle meshes.

## Parameters

| Name | Default | Meaning |
|---|---|---|
| `num_probes` | 8 | Rays per estimated warp |
| `kappa` | 10000 | Concentration of the probes. Larger is narrower. |
| `falloff` | 3 | \(\gamma\) |
| `pixel_filter_sigma` | 0.5 | Width of the [Gaussian pixel filter](../features/camera.md) |
| `unbiased` | False | Use a random number of probes |
| `rr_probability` | 1/8 | Probability of stopping after each probe, if `unbiased` |

Use it like the [path tracer](path.md):

```python
integrator = WarpPathTracer(max_depth=3, num_samples=16)
image = integrator.sample(scene, camera)
```

## Limitations

- **Bias** from the finite number of probes, and because the probes rarely come very close to a silhouette. In the [test](../guides/checking-gradients.md) with a moving sphere, the gradient is about 7% too small.
- Memory grows as with [autodiff](path.md#memory), and there are `num_probes` extra rays per segment.
- The paper's variance reduction is not implemented.

## Files

- `diff_render/warp.py`
- `diff_render/vmf.py`

## API

[`WarpPathTracer`](../api/integrators.md#api-WarpPathTracer), [`BoundaryTest`](../api/integrators.md#api-BoundaryTest). All entries: [Integrators API](../api/integrators.md).

## Renders

<figure>
<div class="compare pale">
<img alt="Warped-area sampling" src="../images/boundary_warp_jvp.jpg"/>
<img alt="Finite differences" src="../images/boundary_fd_grad.jpg"/>
</div>
<figcaption>Derivative of the image as the teapot moves to the right, with 1024 samples per pixel. Red pixels get brighter. Measurements: <a href="../guides/checking-gradients.html">Checking gradients</a>.</figcaption>
</figure>

## References

S. Bangaru, T.-M. Li, F. Durand. [Unbiased Warped-Area Sampling for Differentiable Rendering](https://people.csail.mit.edu/sbangaru/projects/was-2020/). ACM Transactions on Graphics 39(6), 2020.
