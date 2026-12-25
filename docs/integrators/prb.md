# Path replay (PRB)

## Description

Path replay backpropagation (Vicini et al. 2021) computes the same gradient as [autodiff](path.md) for materials, textures and lights, without storing the paths. It uses two passes:

1. **Primal.** Render the image without gradients. Keep only the radiance \(L\) of each path.
2. **Adjoint.** Restart the random number generator, which gives exactly the same paths, and backpropagate at each bounce separately.

At bounce \(k\), the gradient of the BSDF needs the light that arrives from the rest of the path. It is not known yet when walking from the camera, but it follows from the total: subtract the light that was already collected.

$$
L = L_{e,1} + \underbrace{\beta_1 L_{e,2} + \beta_2 L_{e,3} + \dots}_{L_\text{current}}, \qquad L_\text{current} \leftarrow L_\text{current} - \beta_{k-1} L_{e,k}.
$$

After the subtraction, \(L_\text{current} = \beta_{k-1} \frac{f_k}{p_k} L_{i,k}\), where \(L_{i,k}\) is the incident light. It contains the BSDF value \(f_k\), so dividing by it gives the contribution of the bounce to the gradient, for an adjoint radiance \(\delta L\):

$$
\delta L \cdot \left( \beta_{k-1}\,\partial_{\boldsymbol{\pi}} L_{e,k} + L_\text{current}\,\frac{\partial_{\boldsymbol{\pi}} f_k}{f_k} \right).
$$

The post [derives both steps](https://usharma002.github.io/posts/intro-to-differentiable-rendering/#dynamic-suffix-reconstruction).

`relative_grad` computes \(f / \text{detach}(f)\), whose value is 1 and whose derivative is \(\partial_{\boldsymbol{\pi}} f / f\).

<figure class="paper">
<img alt="A path from the camera is retraced along the same bounces" src="../images/post/prb.png"/>
<figcaption>The adjoint path (black) and the replayed path (green) are the same, so the time grows linearly with the depth. Red dots: the derivatives at each hit. Image by <a href="#references">Vicini et al.</a></figcaption>
</figure>

## Usage

The loss is not part of the renderer, so its derivative with respect to the image has to be passed in. PyTorch can compute it:

```python
integrator = PRBPathTracer(max_depth=4, num_samples=64)

image = integrator.sample_path(scene, camera, seed=0).requires_grad_()
loss = ((image - target) ** 2).mean()
loss.backward()

integrator.sample_adjoint(scene, camera, image, image.grad)
```

`sample_path` always has to run first, since it stores the seed and the radiance of the paths. Gradients are added to the `.grad` of all parameters that require them.

## Memory

Memory does not depend on `max_depth`. It does grow slowly with `num_samples`, because the radiance of each sample is kept: about 3 MB per sample at 512×512. The computation graph of a single bounce is the only other cost. See [Benchmarks](../features/benchmarks.md).

## Limitations

- The next ray is detached, so the gradient does not see how a moved surface or a changed index of refraction redirects the rest of the path.
- Where a BSDF value is exactly 0, such as one colour channel of a saturated albedo, \(\partial_{\boldsymbol{\pi}} f / f\) is undefined and the gradient is set to 0. Start from small positive values instead.
- [Silhouettes and shadows](index.md) are missing, as with autodiff.

## Files

- `diff_render/prb.py`

## API

[`PRBPathTracer`](../api/integrators.md#api-PRBPathTracer), [`relative_grad`](../api/integrators.md#api-relative_grad). All entries: [Integrators API](../api/integrators.md).

## References

D. Vicini, S. Speierer, W. Jakob. [Path Replay Backpropagation: Differentiating Light Paths using Constant Memory and Linear Time](https://rgl.epfl.ch/publications/Vicini2021PathReplay). ACM Transactions on Graphics 40(4), 2021.
