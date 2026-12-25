# Feature list

| Feature | Description |
|---|---|
| [Scene loading](scene-loading.md) | Mitsuba-style XML with OBJ and PLY meshes |
| [Scene parameters](parameters.md) | Read, replace and optimize any tensor by name |
| [Meshes](meshes.md) | Indexed triangles with shared positions |
| [Ray intersection](intersection.md) | BVH on the GPU, differentiable hit points |
| [Camera](camera.md) | Pinhole camera with a box or Gaussian pixel filter |
| [Textures and normal maps](textures.md) | Differentiable bilinear lookups |
| [BSDFs](../bsdfs/index.md) | Diffuse, metallic (GGX) and smooth dielectric |
| Integrators: [Path tracer](../integrators/path.md) | Automatic differentiation of the path tracer |
| Integrators: [Path replay](../integrators/prb.md) | Memory that does not grow with the path length (Vicini et al. 2021) |
| Integrators: [Radiative backpropagation](../integrators/rb.md) | Transports derivatives like light (Nimier-David et al. 2020) |
| Integrators: [Reparameterization](../integrators/reparam.md) | Silhouette gradients by rotating rays (Loubet et al. 2019) |
| Integrators: [Warped-area sampling](../integrators/warp.md) | Silhouette gradients from a warp field (Bangaru et al. 2020) |
| [Benchmarks](benchmarks.md) | Time and memory of the reverse-mode methods |
