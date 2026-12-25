# <img src="docs/images/nabla.svg" alt="" width="40" align="top"> Nabla Renderer

[![Documentation](https://img.shields.io/badge/📖_Documentation-Nabla_Renderer-blue?style=for-the-badge)](https://usharma002.github.io/nabla-renderer/)
[![Blog Post](https://img.shields.io/badge/📝_Blog_Post-Differentiable_Rendering-blue?style=for-the-badge)](https://usharma002.github.io/posts/intro-to-differentiable-rendering/)
![Python 3.11+](https://img.shields.io/badge/Python-3.11+-%233776AB.svg?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

Nabla (∇) is a small differentiable path tracer in PyTorch. It computes the gradient of an image with respect to the scene: materials, textures, normal maps, lights and vertex positions. Each method is one short file, written to be read alongside the blog post [Foundations of Physically Based Differentiable Rendering](https://usharma002.github.io/posts/intro-to-differentiable-rendering/).

<div align="center">
  <img src="assets/teapot/teapot_main_split.png" width="80%" alt="A metal teapot, half render and half gradient image">
</div>

## Getting started

Install the [PyTorch build](https://pytorch.org/get-started/locally/) for your CUDA version, then:

```bash
git clone https://github.com/USharma002/nabla-renderer.git
cd nabla-renderer
pip install -r requirements.txt
```

Install `cupy` as well for much faster ray tracing on the GPU.

```python
from diff_render import PathTracer, load_scene_from_xml

scene, camera, info = load_scene_from_xml("scenes/teapot/teapot.xml", override_res=256)

# Choose what to differentiate by name
params = scene.parameters()
[albedo] = params.optimize(["teapot.albedo"])

image = PathTracer(max_depth=3, num_samples=16).sample(scene, camera)
image.mean().backward()
print(albedo.grad)
```

The [inverse rendering guide](https://usharma002.github.io/nabla-renderer/guides/inverse-rendering.html) continues with complete optimizations of an albedo, a texture and an object's position.

## Methods

| Integrator | Method | Use it for |
|---|---|---|
| [`PathTracer`](https://usharma002.github.io/nabla-renderer/integrators/path.html) | Automatic differentiation | Materials, textures and lights |
| [`PRBPathTracer`](https://usharma002.github.io/nabla-renderer/integrators/prb.html) | Path replay backpropagation (Vicini et al. 2021) | The same, with far less memory |
| [`RBPathTracer`](https://usharma002.github.io/nabla-renderer/integrators/rb.html) | Radiative backpropagation (Nimier-David et al. 2020) | The same, with constant memory |
| [`ReparamPathTracer`](https://usharma002.github.io/nabla-renderer/integrators/reparam.html) | Reparameterization (Loubet et al. 2019) | Moving objects |
| [`WarpPathTracer`](https://usharma002.github.io/nabla-renderer/integrators/warp.html) | Warped-area sampling (Bangaru et al. 2020) | Moving objects |

When an object moves, its outline moves too, and plain autodiff misses that. The last two methods include it. Here is the derivative of the image as the teapot moves sideways:

<table>
  <tr>
    <th width="25%">Render</th>
    <th width="25%">Finite differences</th>
    <th width="25%">Warped-area sampling</th>
    <th width="25%">Reparameterization</th>
  </tr>
  <tr>
    <td><img src="assets/teapot/boundary/primal.png" width="100%" alt="Teapot"></td>
    <td><img src="assets/teapot/boundary/fd_grad_coolwarm.png" width="100%" alt="Reference derivative"></td>
    <td><img src="assets/teapot/boundary/warp_jvp_coolwarm.png" width="100%" alt="Derivative from warped-area sampling"></td>
    <td><img src="assets/teapot/boundary/reparam_jvp_coolwarm.png" width="100%" alt="Derivative from reparameterization"></td>
  </tr>
</table>

## Inverse rendering

A planet's texture and a floor's normal map (brightened), recovered from a target image:

<table>
  <tr>
    <th width="33%">Initial</th>
    <th width="33%">Target</th>
    <th width="33%">Result</th>
  </tr>
  <tr>
    <td><img src="assets/planets/initial_render.png" width="100%" alt="Mars"></td>
    <td><img src="assets/planets/target_render.png" width="100%" alt="Earth"></td>
    <td><img src="assets/planets/render_timelapse.gif" width="100%" alt="The planet turning from Mars into Earth"></td>
  </tr>
  <tr>
    <td><img src="docs/images/steps_initial.jpg" width="100%" alt="Flat floor"></td>
    <td><img src="docs/images/steps_target.jpg" width="100%" alt="Floor with a spiral relief"></td>
    <td><img src="docs/images/steps_final.jpg" width="100%" alt="Recovered relief"></td>
  </tr>
</table>

More images are in the [gallery](https://usharma002.github.io/nabla-renderer/gallery.html).

## Benchmarks

At 512×512 and 128 samples per pixel, path replay needs 10 times less memory than autodiff and radiative backpropagation 28 times less. They take 2.0 and 1.5 times as long. `python tests/benchmark.py` repeats the measurement.

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/benchmark_dark.svg">
    <img src="docs/images/benchmark_light.svg" width="98%" alt="Peak memory and time of the three methods">
  </picture>
</div>

## Planned

- Differentiable rendering of signed distance functions (Vicini et al. 2022)

## License

[MIT](LICENSE). The paper figures in `docs/images/post` belong to their authors.
