# Checking gradients

## Finite differences

Every estimator can be compared with finite differences, which only need two renders:

$$
\partial_{\boldsymbol{\pi}} I \approx \frac{I(\boldsymbol{\pi} + h) - I(\boldsymbol{\pi} - h)}{2h}.
$$

<figure class="paper small">
<img alt="The slope of the line through two points around x approximates the tangent" src="../images/post/central_difference.svg"/>
<figcaption>The slope between two points on either side of \(x\) approximates the derivative there.</figcaption>
</figure>

Both renders have to use the same random numbers. Otherwise their noise is divided by \(2h\) and hides the derivative.

```python
import torch
from diff_render import PathTracer, load_scene_from_xml

scene, camera, _ = load_scene_from_xml("scenes/box_cubes/box_cubes.xml", override_res=128)
params = scene.parameters()
initial = params["red_cube.albedo"].clone()

@torch.no_grad()
def mean_brightness(offset):
    params["red_cube.albedo"] = initial + offset
    torch.manual_seed(0)
    return PathTracer(3, 256).sample(scene, camera).mean().item()

h = 0.05
print((mean_brightness(h) - mean_brightness(-h)) / (2 * h))

params["red_cube.albedo"] = initial
[albedo] = params.optimize(["red_cube.albedo"])
PathTracer(3, 16).sample(scene, camera).mean().backward()
print(albedo.grad.sum().item())
```

A small \(h\) is needed for accuracy, but silhouettes and shadows only show up if enough rays cross them. For moving objects use many samples and an \(h\) of about a pixel.

## Results

The gradients of the reverse-mode methods are within 10% of finite differences:

| Scene | Parameter | Finite differences | AD | PRB | RB |
|---|---|---|---|---|---|
| Box Cubes | `red_cube.albedo` | 0.0576 | 0.0569 | 0.0569 | 0.0569 |
| Box Cubes | `light.emission` | 0.0468 | 0.0468 | 0.0468 | 0.0471 |
| Box Cubes | `floor.roughness` | 0.3609 | 0.3619 | 0.3619 | 0.3387 |
| Teapot | `teapot.albedo` | 0.0978 | 0.0979 | 0.0979 | 0.0982 |
| Teapot | `floor.roughness` | −0.5588 | −0.5843 | −0.5843 | −0.5734 |
| Bumpy floor | `floor.positions` | 178.0 | 171.4 | 171.4 | not tested |

For moving silhouettes, the table compares the derivative images of a glowing sphere that moves sideways. The scale is the factor between the estimate and the reference:

| Integrator | Correlation | Scale |
|---|---|---|
| [Warped-area sampling](../integrators/warp.md) | 0.939 | 0.926 |
| [Reparameterization](../integrators/reparam.md) | 0.954 | 1.149 |

## Moving the teapot

The derivative of the teapot image, with both boundary methods, plain autodiff and finite differences:

<figure>
<div class="compare pale" data-start="0.5 0.62">
<img alt="Finite differences" src="../images/boundary_fd_grad.jpg"/>
<img alt="Warped-area sampling" src="../images/boundary_warp_jvp.jpg"/>
<img alt="Reparameterization" src="../images/boundary_reparam_jvp.jpg"/>
<img alt="Path tracer (AD)" src="../images/boundary_ad_jvp.jpg"/>
</div>
<figcaption>The teapot moves to the right. All images use the same colour scale.</figcaption>
</figure>

Compared with finite differences, over averages of 8×8 pixels:

| Integrator | Correlation | Scale |
|---|---|---|
| [Warped-area sampling](../integrators/warp.md) | 0.917 | 1.002 |
| [Reparameterization](../integrators/reparam.md) | 0.925 | 1.041 |
| [Path tracer (AD)](../integrators/path.md) | 0.764 | 0.973 |

Plain autodiff misses the outline and the shadow of the teapot. It still gets the reflections on its surface.
