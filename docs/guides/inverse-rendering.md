# Inverse rendering

Inverse rendering finds the scene that explains an image: render, compare with the target, follow the gradient, repeat. Each example here is complete and can be pasted into a script in the repository's root folder.

## Recover an albedo

The target is rendered from the original scene. The optimization then starts from a wrong colour.

```python
import torch
from diff_render import PathTracer, load_scene_from_xml

scene, camera, info = load_scene_from_xml("scenes/teapot/teapot.xml", override_res=256)
params = scene.parameters()
integrator = PathTracer(max_depth=3, num_samples=16)

def render():
    torch.manual_seed(0)
    return integrator.sample(scene, camera)

with torch.no_grad():
    target = render()

params["teapot.albedo"] = [0.2, 0.5, 0.2]
optimizer = torch.optim.Adam(params.optimize(["teapot.albedo"]), lr=0.05)

for i in range(50):
    optimizer.zero_grad()
    loss = ((render() - target) ** 2).mean()
    loss.backward()
    optimizer.step()

    with torch.no_grad():
        params["teapot.albedo"].clamp_(0.0, 1.0)

print(params["teapot.albedo"])  # close to [0.95, 0.95, 0.98]
```

!!! note
    Here every render uses the same random numbers, so the noise in the target and in the renders cancels. A real target has different noise. The mean squared error then favours darker, less noisy images, which shifts the result. Use more samples, or two independent renders per step: one for the difference to the target and one for the gradient.

## Recover a texture

A texture has many parameters but the same kind of gradient. [Path replay](../integrators/prb.md) saves memory, which allows more samples or a higher resolution. It needs the derivative of the loss with respect to the image:

```python
import torch
from diff_render import PRBPathTracer, load_scene_from_xml

scene, camera, _ = load_scene_from_xml("scenes/planets/mars.xml", override_res=256)
target_scene, _, _ = load_scene_from_xml("scenes/planets/earth.xml", override_res=256)

integrator = PRBPathTracer(max_depth=4, num_samples=32)
target = integrator.sample_path(target_scene, camera, seed=0)

[texture] = scene.parameters().optimize(["planet.texture"])
optimizer = torch.optim.Adam([texture], lr=0.1)

for i in range(20):
    optimizer.zero_grad()

    # Render, and differentiate the loss with respect to the image
    image = integrator.sample_path(scene, camera, seed=0).requires_grad_()
    loss = ((image - target) ** 2).mean()
    loss.backward()

    # Backpropagate from the image to the texture
    integrator.sample_adjoint(scene, camera, image, image.grad)
    optimizer.step()

    with torch.no_grad():
        texture.clamp_(0.0, 1.0)
```

<figure>
<div class="compare">
<img alt="Initial" src="../images/planet_initial.jpg"/>
<img alt="Optimization" src="../images/planet_progress.gif"/>
<img alt="Target" src="../images/planet_target.jpg"/>
</div>
<figcaption>The same optimization at 1024×1024 and 128 samples per pixel, from the notebook <code>render_scenes.ipynb</code>.</figcaption>
</figure>

A normal map works the same way, with `"floor.normal_map"` in `scenes/steps/scene.xml`.

## Move an object

When an object moves, the image changes along its silhouette, so the gradient needs [warped-area sampling](../integrators/warp.md) or [reparameterization](../integrators/reparam.md). The example optimizes a single offset instead of the positions themselves:

```python
import torch
import trimesh
from diff_render import Camera, Mesh, Scene, WarpPathTracer

sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.6)
scene = Scene()
scene.add_mesh(Mesh.from_trimesh(sphere, "cuda", emission=[1.0, 1.0, 1.0]), "sphere")
camera = Camera(pos=[0, 0, 3], target=[0, 0, 0], fov=45, res=64)

params = scene.parameters()
base = params["sphere.positions"].clone()
integrator = WarpPathTracer(max_depth=1, num_samples=16)

def render(offset):
    params["sphere.positions"] = base + offset
    return integrator.sample(scene, camera)

with torch.no_grad():
    target = render(torch.tensor([0.2, 0.1, 0.0], device="cuda"))

offset = torch.zeros(3, device="cuda", requires_grad=True)
optimizer = torch.optim.Adam([offset], lr=0.02)

for i in range(60):
    optimizer.zero_grad()
    loss = ((render(offset) - target) ** 2).mean()
    loss.backward()
    optimizer.step()

print(offset)  # x and y close to 0.2 and 0.1
```

The gradient only exists where the object and its target overlap or touch in the image. Start close enough, or blur both images first.

## Optimize a shape

`params.optimize(["mesh.positions"])` optimizes every vertex. Plain gradient descent moves single vertices and quickly tangles the mesh. Add a smoothness term to the loss, or use the preconditioned steps of [Large Steps in Inverse Rendering of Geometry](https://rgl.epfl.ch/publications/Nicolet2021Large) (Nicolet et al. 2021). Nabla does not include either.
