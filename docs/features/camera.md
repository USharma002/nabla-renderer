# Camera

## Description

A pinhole camera, given by its position, the point it looks at, the vertical field of view in degrees and the resolution.

```python
from diff_render import Camera

camera = Camera(pos=[0, 1, 4], target=[0, 0, 0], fov=45, res=(640, 360))
camera.look_at(pos=[2, 1, 4], target=[0, 0, 0])
```

## Pixel filters

Each sample is one random ray per pixel, and a pixel is the average of its samples. How the rays spread over the pixel sets the filter:

| Filter | Rays | Used by |
|---|---|---|
| Box | `sample()`: uniform inside the pixel | `PathTracer`, `PRBPathTracer`, `RBPathTracer` |
| Gaussian | `sample_gaussian()`: \(\sigma = 0.5\) pixels | `ReparamPathTracer`, `WarpPathTracer` |

The last two integrators move the rays, which needs a smooth filter. The Gaussian gives a slightly softer image.

## Reference

`diff_render/camera.py`, `diff_render/ray.py` · API: [`Camera`](../api/camera.md#api-Camera), [`Ray`](../api/camera.md#api-Ray)
