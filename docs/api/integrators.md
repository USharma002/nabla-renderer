# Integrators API

## *class* diff_render.**PathTracer**(max_depth=5, num_samples=128) <span class="src">path.py</span> { #api-PathTracer .api data-toc-label="PathTracer" }

Path tracer for autodiff. See [Path tracer](../integrators/path.md).

*field* **max_depth** : int
:   Number of surfaces that a path can visit

*field* **num_samples** : int
:   Samples per pixel

**sample**(scene, camera) → (H, W, 3)
:   Renders the image. Differentiable.

    - **Parameter** `scene` ([Scene](scene.md#api-Scene)): Scene
    - **Parameter** `camera` ([Camera](camera.md#api-Camera)): Camera

**trace_path**(scene, camera) → (H, W, 3)
:   Renders one sample per pixel

**sample_jvp**(scene_fn, θ, dθ, camera, seed=42) → (H, W, 3)
:   Renders the derivative of the image for figures and tests. Slow; use `backward()` to optimize.

    - **Parameter** `scene_fn` (function): Returns the scene for a parameter value
    - **Parameter** `θ, dθ` (Tensor): Parameter value and the direction in which it changes
    - **Parameter** `seed` (int): Random seed

## diff_render.path.**radiance**(scene, ray, max_depth) <span class="src">path.py</span> { #api-radiance .api data-toc-label="radiance" }

Estimates the radiance arriving along each ray with one random path.

- **Parameter** `scene` ([Scene](scene.md#api-Scene)): Scene
- **Parameter** `ray` ([Ray](camera.md#api-Ray)): Rays
- **Parameter** `max_depth` (int): Number of surfaces to visit
- **Returns** → Tensor (..., 3)

## *class* diff_render.**PRBPathTracer**(max_depth=5, num_samples=128) <span class="src">prb.py</span> { #api-PRBPathTracer .api data-toc-label="PRBPathTracer" }

Path replay backpropagation. See [Path replay](../integrators/prb.md).

**sample_path**(scene, camera, seed=42) → (H, W, 3)
:   Renders the image without gradients and stores the radiance of every path

**sample_adjoint**(scene, camera, \_primal_img, dL)
:   Replays the paths of the last `sample_path` call and adds to the gradients of the scene

    - **Parameter** `_primal_img`: Not used
    - **Parameter** `dL` ((H, W, 3)): Derivative of the loss with respect to the image

## diff_render.prb.**relative_grad**(x) <span class="src">prb.py</span> { #api-relative_grad .api data-toc-label="relative_grad" }

Returns 1 with the gradient dx / x, or 0 where x is 0.

## *class* diff_render.**RBPathTracer**(max_depth=5, num_samples=128) <span class="src">rb.py</span> { #api-RBPathTracer .api data-toc-label="RBPathTracer" }

Radiative backpropagation. See [Radiative backpropagation](../integrators/rb.md).

**sample_path**(scene, camera, seed=42) → (H, W, 3)
:   Renders the image without gradients

**radiative_backprop**(scene, camera, dL)
:   Traces adjoint paths and adds to the gradients of the scene

    - **Parameter** `dL` ((H, W, 3)): Derivative of the loss with respect to the image

## *class* diff_render.**ReparamPathTracer**(max_depth=5, num_samples=128, num_probes=4, kappa=1000.0, roughness_threshold=0.15, pixel_filter_sigma=0.5) <span class="src">reparam.py</span> { #api-ReparamPathTracer .api data-toc-label="ReparamPathTracer" }

Path tracer with rays that follow silhouettes. See [Reparameterization](../integrators/reparam.md). Has the methods of [PathTracer](#api-PathTracer).

## diff_render.reparam.**build_local_rotation**(scene, ray, num_probes, kappa) <span class="src">reparam.py</span> { #api-build_local_rotation .api data-toc-label="build_local_rotation" }

Rotation that follows the silhouette near each ray. Its value is the identity.

- **Parameter** `scene` ([Scene](scene.md#api-Scene)): Scene
- **Parameter** `ray` ([Ray](camera.md#api-Ray)): Rays
- **Parameter** `num_probes` (int): Rays per estimate
- **Parameter** `kappa` (float): Concentration of the rays
- **Returns** → Tensor (..., 3, 3)

## *class* diff_render.**WarpPathTracer**(max_depth=5, num_samples=128, num_probes=8, kappa=1e4, falloff=3.0, pixel_filter_sigma=0.5, unbiased=False, rr_probability=1/8) <span class="src">warp.py</span> { #api-WarpPathTracer .api data-toc-label="WarpPathTracer" }

Path tracer with warped-area sampling. See [Warped-area sampling](../integrators/warp.md). Has the methods of [PathTracer](#api-PathTracer).

**estimate_warp**(scene, boundary, ray) → (warp, divergence)
:   Warp of the ray directions and its divergence. Both have the value 0 and only carry gradients.

## *class* diff_render.warp.**BoundaryTest**(scene) <span class="src">warp.py</span> { #api-BoundaryTest .api data-toc-label="BoundaryTest" }

The boundary test B: 0 on silhouettes and positive elsewhere.

**\_\_call\_\_**(si, direction) → (..., 1)
:   Evaluates B

    - **Parameter** `si` ([SurfaceInteraction](scene.md#api-SurfaceInteraction)): Hits
    - **Parameter** `direction` ((..., 3)): Directions of the rays
