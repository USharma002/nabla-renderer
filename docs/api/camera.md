# Camera API

## *class* diff_render.**Camera** <span class="src">camera.py</span> { #api-Camera .api data-toc-label="Camera" }

Pinhole camera. See [Camera](../features/camera.md).

**Camera**(pos, target, up, fov=60, res=128, device='cuda')
:   Creates a camera

    - **Parameter** `pos, target, up` ((3,)): Position, the point to look at, and the up direction (0, 1, 0)
    - **Parameter** `fov` (float): Vertical field of view in degrees
    - **Parameter** `res` (int or (width, height)): Resolution
    - **Parameter** `device` (str): `cuda` or `cpu`

*field* **width, height** : int
:   Resolution

*field* **origins** : (H, W, 3)
:   Camera position, repeated for every pixel

**look_at**(pos, target, up=(0, 1, 0))
:   Moves the camera

**sample**() → [Ray](camera.md#api-Ray)
:   One ray per pixel, uniform within the pixel

**sample_gaussian**(sigma=0.5, truncation=4.0) → [Ray](camera.md#api-Ray)
:   One ray per pixel from a Gaussian filter

    - **Parameter** `sigma` (float): Width in pixels
    - **Parameter** `truncation` (float): Cut-off, in multiples of `sigma`

**gaussian_filter_weight**(dirs, sigma=0.5) → (H, W, 1)
:   Weight with the value 1 and the derivative of the Gaussian filter, for rays that a boundary integrator moves

## *class* diff_render.ray.**Ray**(origins, dirs) <span class="src">ray.py</span> { #api-Ray .api data-toc-label="Ray" }

A set of rays.

*field* **origins** : (..., 3)
:   Start points

*field* **dirs** : (..., 3)
:   Unit directions

**detach**() → [Ray](#api-Ray)
:   The same rays without gradients
