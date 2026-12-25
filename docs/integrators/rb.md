# Radiative backpropagation (RB)

## Description

Radiative backpropagation (Nimier-David et al. 2020) treats the derivative as a kind of light. The camera emits the *adjoint radiance* \(A_e\), the derivative of the loss with respect to each pixel. It travels through the scene and scatters like light, and wherever it meets a surface it adds to the gradient of that surface's parameters.

An adjoint path carries \(A_e\) times the throughput \(\beta\). At hit \(k\) it adds

$$
A_e\,\beta_{k-1} \cdot \left( \partial_{\boldsymbol{\pi}} L_{e,k} + \frac{\partial_{\boldsymbol{\pi}} f_k}{p_k}\,L_{i,k} \right), \qquad \beta_k = \beta_{k-1}\,\frac{f_k}{p_k}.
$$

The incident light \(L_{i,k}\) is unknown, so a new path is traced from every hit to estimate it. The post derives the method [from the differential rendering equation](https://usharma002.github.io/posts/intro-to-differentiable-rendering/#adjoint-radiance-and-operator-formulation).

<figure class="paper">
<img alt="Every hit of the adjoint path starts another path" src="../images/post/rb.png"/>
<figcaption>The adjoint path (black) starts a new path (grey) at every hit to estimate the incident light. Red dots: the derivatives. Image by <a href="prb.html#references">Vicini et al.</a></figcaption>
</figure>

## Usage

```python
integrator = RBPathTracer(max_depth=4, num_samples=64)

image = integrator.sample_path(scene, camera, seed=0).requires_grad_()
loss = ((image - target) ** 2).mean()
loss.backward()

integrator.radiative_backprop(scene, camera, image.grad)
```

The adjoint paths are independent of the paths in the image. The two calls can use different sample counts, through two integrators.

## Cost

Memory depends neither on `max_depth` nor on `num_samples`. The time grows with the square of `max_depth`, because every one of the \(K\) hits starts a path of up to \(K\) segments. [Path replay](prb.md) avoids those extra paths.

The paper also describes faster variants that replace \(L_i\) by a constant, at the price of a bias. This is the unbiased version.

## Limitations

The same as for [path replay](prb.md#limitations), except that a BSDF value of 0 is handled correctly.

## Files

- `diff_render/rb.py`

## API

[`RBPathTracer`](../api/integrators.md#api-RBPathTracer). All entries: [Integrators API](../api/integrators.md).

## References

M. Nimier-David, S. Speierer, B. Ruiz, W. Jakob. [Radiative Backpropagation: An Adjoint Method for Lightning-Fast Differentiable Rendering](https://rgl.epfl.ch/publications/NimierDavid2020Radiative). ACM Transactions on Graphics 39(4), 2020.
