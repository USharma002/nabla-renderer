# Scene parameters

## Description

`scene.parameters()` returns all tensors in the scene by name, like `mi.traverse` in Mitsuba 3. A name is the mesh and the attribute, such as `teapot.albedo`.

**Read and replace**

```python
params = scene.parameters()
print(params)  # lists all names and shapes

params["teapot.albedo"] = [0.2, 0.5, 0.2]
```

**Optimize.** `optimize` turns on gradients and returns the tensors for a PyTorch optimizer, which then changes the scene directly:

```python
optimizer = torch.optim.Adam(params.optimize(["teapot.albedo", "floor.roughness"]), lr=0.02)
```

Clamp the values after each step where needed, for example an albedo to \([0, 1]\).

**Compute a parameter.** It can also depend on another tensor, such as an offset. Assign it before every render:

```python
offset = torch.zeros(3, device="cuda", requires_grad=True)
base = params["teapot.positions"].clone()

params["teapot.positions"] = base + offset
```

## Names

| Attribute | Shape | Meaning |
|---|---|---|
| `positions` | (P, 3) | Vertex positions |
| `normals` | (V, 3) | Shading normals |
| `texcoords` | (V, 2) | Texture coordinates |
| `albedo` | (3,) or (F, 3) | Colour |
| `emission` | (3,) or (F, 3) | Emitted radiance |
| `roughness` | (1,) or (F, 1) | Roughness of metal |
| `ior` | (1,) or (F, 1) | Index of refraction of glass |
| `texture` | (H, W, 3) | Replaces the albedo |
| `normal_map` | (H, W, 3) | Perturbs the normals |

P, V and F are the numbers of positions, vertices and triangles. Parameters that a mesh does not have are not listed.

!!! note
    Changing `positions` drops the old `normals`. They are then [computed from the positions](meshes.md#normals).

## Reference

`diff_render/parameters.py` · API: [`SceneParameters`](../api/scene.md#api-SceneParameters)
