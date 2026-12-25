# Nabla

A differentiable renderer in PyTorch · [GitHub](https://github.com/USharma002/nabla-renderer) · [Blog post](https://usharma002.github.io/posts/intro-to-differentiable-rendering/)

<figure>
<img class="hero" alt="A metal teapot, half render and half gradient image" src="images/teapot_split.jpg"/>
<figcaption>A render and its gradient image. <a href="gallery.html">View the gallery</a></figcaption>
</figure>

Nabla (∇) is a small path tracer that computes the gradient of an image with respect to the scene: materials, textures, normal maps, lights and vertex positions. Each method is one short file, written to be read and changed. The theory behind them is in the post [Foundations of Physically Based Differentiable Rendering](https://usharma002.github.io/posts/intro-to-differentiable-rendering/).

| To | Go to |
|---|---|
| Optimize a scene | [Inverse rendering](guides/inverse-rendering.md) |
| Pick a method | [Choosing an integrator](guides/choosing.md) |
| Understand the methods | [Integrators](integrators/index.md) |

## Getting started

### Installation {#install}

You need Python 3.11+ and a [PyTorch build](https://pytorch.org/get-started/locally/) for your CUDA version.

```powershell
git clone https://github.com/USharma002/nabla-renderer.git
cd nabla-renderer
pip install -r requirements.txt
```

Install `cupy` as well for much faster ray tracing on the GPU.

### Render an image {#render}

```python
import torch
from diff_render import PathTracer, load_scene_from_xml

scene, camera, info = load_scene_from_xml("scenes/teapot/teapot.xml", override_res=256)
integrator = PathTracer(max_depth=4, num_samples=64)

with torch.no_grad():
    image = integrator.sample(scene, camera)  # (height, width, 3), linear RGB
```

### Compute a gradient {#gradient}

Every tensor in the scene has a name. Choose the ones to optimize, render, and call `backward()`:

```python
params = scene.parameters()
[albedo] = params.optimize(["teapot.albedo"])

image = PathTracer(max_depth=4, num_samples=8).sample(scene, camera)
image.mean().backward()
print(albedo.grad)
```

## Architecture

### From scene to gradient {#pipeline}

| Step | File | What happens |
|---|---|---|
| Load | `scene_parser.py` | Parses the XML into a `Scene` of `Mesh` objects and a `Camera`. |
| Generate rays | `camera.py` | One random ray per pixel and sample. |
| Find the triangle | `bvh.py`, `bvh_cuda.py` | Traverses the BVH, without gradients. |
| Intersect | `scene.py` | Intersects that triangle again with PyTorch operations, so that the hit point depends on its vertices. |
| Shade | `bsdf.py`, `texture.py` | Looks up the material, samples a direction and evaluates the BSDF. |
| Integrate | `path.py` and the other integrators | Repeats this for each bounce and adds up the light. |
| Differentiate | PyTorch, or `prb.py`, `rb.py` | Carries the gradient of the loss back to the parameters. |

### Conventions {#conventions}

- **Images** are `(height, width, 3)` in linear RGB. For display, use `image.clamp(0, 1) ** (1 / 2.2)`.
- **Directions** point away from the surface: \(\omega_o\) (`wo`) towards the camera, \(\omega_i\) (`wi`) towards the light.
- **Local frame.** The normal is \(+z\).
- **Cosine.** `BSDF.eval` includes it: \(f(\omega_o, \omega_i)\,\cos\theta_i\).
- **Random numbers.** Call `torch.manual_seed` to repeat a render.

<figure class="diagram">
<svg aria-label="Directions at a surface point" class="dg" role="img" viewBox="0 0 640 190">
<path class="ln" d="M120 160 H540"/>
<text class="muted" x="480" y="180">surface</text>
<path class="ln" d="M330 160 V38" marker-end="url(#dg-arrow)"/>
<text x="342" y="52"><tspan class="m">n</tspan> = +<tspan class="m">z</tspan></text>
<path class="acc" d="M330 160 L205 68" marker-end="url(#dg-arrow-acc)"/>
<text x="100" y="58"><tspan class="m">ωₒ</tspan> (wo): camera side</text>
<path class="acc" d="M330 160 L458 64" marker-end="url(#dg-arrow-acc)"/>
<text x="452" y="54"><tspan class="m">ωᵢ</tspan> (wi): light side</text>
<path class="ln" d="M330 118 A42 42 0 0 1 363.6 134.8"/>
<text class="m" x="344" y="112">θ</text>
<circle cx="330" cy="160" r="3.5"/>
</svg>
<figcaption>Both directions point away from the surface.</figcaption>
</figure>

## Limitations

- Paths find lights by hitting them, so small lights are noisy.
- Moving silhouettes need [reparameterization](integrators/reparam.md) or [warped-area sampling](integrators/warp.md), which have a small bias.
- The BVH is rebuilt on the CPU when the geometry changes, which is slow for large meshes.

For large scenes, use [Mitsuba 3](https://mitsuba-renderer.org/).
