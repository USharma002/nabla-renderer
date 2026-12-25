# Path tracer (AD)

## Description

`radiance` follows one random path per ray. At every hit it adds the emitted light, weighted by the throughput \(\beta\) of the path so far, and then samples the BSDF for the next direction:

$$
L = \sum_{k=1}^{K} \beta_{k-1}\,L_{e,k}, \qquad \beta_k = \beta_{k-1}\,\frac{f_k}{p_k}, \qquad \beta_0 = 1.
$$

\(L_{e,k}\) is the light emitted at hit \(k\), \(f_k\) the BSDF including the cosine, and \(p_k\) the density of the sampled direction. \(K\) is `max_depth`, the number of surfaces a path can visit: 1 shows only the lights themselves, 2 adds direct illumination.

All of this uses PyTorch operations, so `backward()` differentiates it:

```python
integrator = PathTracer(max_depth=3, num_samples=16)
image = integrator.sample(scene, camera)
loss = ((image - target) ** 2).mean()
loss.backward()
```

## Memory

Autograd keeps the intermediate values of all samples and bounces until `backward()`, so memory grows with `num_samples` and `max_depth`. [Path replay](prb.md) computes the same gradient without storing them.

If memory runs out and the derivative of the loss with respect to the image, `dL`, is known, split the samples into several calls. Only one of them is in memory at a time:

```python
integrator = PathTracer(max_depth=3, num_samples=1)
for _ in range(spp):
    image = integrator.sample(scene, camera)
    (image * dL / spp).sum().backward()
```

## Gradient images

`sample_jvp` renders the derivative of every pixel for one parameter that changes in a given direction. It is meant for figures and tests. It differentiates twice and is much slower than `backward()`, so do not use it to optimize.

```python
initial = params["teapot.albedo"].clone()

def scene_fn(x):
    params["teapot.albedo"] = initial + x
    return scene

x = torch.zeros((), device="cuda")
gradient = PathTracer(3, 64).sample_jvp(scene_fn, x, torch.ones_like(x), camera)
```

## Limitations

The derivative misses moving [silhouettes and shadows](index.md). It is correct for materials, textures, normal maps and emission, and for shapes as long as no outline moves.

## Files

- `diff_render/path.py`

## API

[`PathTracer`](../api/integrators.md#api-PathTracer), [`radiance`](../api/integrators.md#api-radiance). All entries: [Integrators API](../api/integrators.md).

## Renders

<div class="row">
<figure>
<div class="compare">
<img alt="Nabla" src="../images/teapot_nabla.jpg"/>
<img alt="Mitsuba 3" src="../images/teapot_ref.jpg"/>
</div>
<figcaption>Against Mitsuba 3: metal teapot on a very rough metal floor. Nabla is 2.5% brighter, because its masking term differs.</figcaption>
</figure>
<figure>
<div class="compare pale">
<img alt="Autodiff" src="../images/albedo_grad_ad.jpg"/>
<img alt="Finite differences" src="../images/albedo_grad_fd.jpg"/>
</div>
<figcaption>Against finite differences: derivative of the image as the bunny's albedo increases. Red pixels get brighter.</figcaption>
</figure>
</div>
