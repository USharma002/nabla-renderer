# Scene API

## diff_render.**load_scene_from_xml**(xml_path, device='cuda', override_res=None) <span class="src">scene_parser.py</span> { #api-load_scene_from_xml .api data-toc-label="load_scene_from_xml" }

Loads a scene file. See [Scene loading](../features/scene-loading.md).

- **Parameter** `xml_path` (str): Path of the XML file. Meshes and images are found relative to it.
- **Parameter** `device` (str): `cuda` or `cpu`. Without a GPU, always the CPU.
- **Parameter** `override_res` (int or (width, height)): Replaces the resolution from the file
- **Returns** → ([Scene](scene.md#api-Scene), [Camera](camera.md#api-Camera), dict): The dictionary holds `integrator` and `sample_count` from the file.

## *class* diff_render.**Scene** <span class="src">scene.py</span> { #api-Scene .api data-toc-label="Scene" }

A collection of named meshes. See [Ray intersection](../features/intersection.md).

*field* **meshes** : dict[str, [Mesh](mesh.md#api-Mesh)]
:   The meshes by name, in the order they were added

**add_mesh**(mesh, name=None)
:   Adds a mesh. Without a name it is called `mesh_0`, `mesh_1` and so on. Raises a `ValueError` if the name is taken.

**get_mesh**(name) → [Mesh](mesh.md#api-Mesh)
:   The mesh with that name

**parameters**() → [SceneParameters](#api-SceneParameters)
:   All tensors in the scene by name

**intersect**(ray) → [SurfaceInteraction](scene.md#api-SurfaceInteraction)
:   Finds the closest hit of every ray. Differentiable with respect to the rays and all scene parameters.

    - **Parameter** `ray` ([Ray](camera.md#api-Ray)): Rays of any shape `(..., 3)`

**gather**(attribute) → Tensor
:   Joins an attribute of all meshes, with one row per triangle

    - **Parameter** `attribute` (str): For example `"albedo"` or `"triangles"`

**mesh_index**() → Tensor
:   Index of the mesh that each triangle belongs to, (F, 1)

## *class* diff_render.**SceneParameters** <span class="src">parameters.py</span> { #api-SceneParameters .api data-toc-label="SceneParameters" }

Dictionary of all tensors in a scene, with names such as `"teapot.albedo"`. See [Scene parameters](../features/parameters.md). Supports `in`, `len`, iteration, `keys()`, `items()` and `print`.

**optimize**(keys) → list[Tensor]
:   Turns on gradients for the given parameters and returns the new tensors, in the given order, for an optimizer

    - **Parameter** `keys` (list[str]): Parameter names

**\_\_getitem\_\_**(key) → Tensor
:   Reads a parameter. Raises a `KeyError` that lists the valid names if it does not exist.

**\_\_setitem\_\_**(key, value)
:   Replaces a parameter. Values that are not tensors are converted. Setting `positions` discards the normals of the mesh.

## *class* diff_render.**SurfaceInteraction** <span class="src">interaction.py</span> { #api-SurfaceInteraction .api data-toc-label="SurfaceInteraction" }

What each ray hit. Fields of rays that missed have no meaning.

*field* **valid** : (..., 1) bool
:   Whether the ray hit anything

*field* **t** : (..., 1)
:   Distance along the ray

*field* **p** : (..., 3)
:   Hit point on the ray

*field* **motion_p** : (..., 3)
:   Hit point that moves along with the surface

*field* **n** : (..., 3)
:   Shading normal, after normal mapping

*field* **geometric_n** : (..., 3)
:   Normal of the triangle

*field* **barycentric** : (..., 3)
:   Barycentric coordinates

*field* **triangle** : (...) int
:   Index of the triangle, over all meshes

*field* **mesh** : (..., 1) int
:   Index of the mesh

*field* **emission** : (..., 3)
:   Emitted radiance

*field* **bsdf** : [BSDF](bsdf.md#api-BSDF)
:   Material at the hit

**is_valid**() → Tensor
:   The field `valid`

**path_weight**(f, pdf) → Tensor
:   The factor f / pdf for the path throughput, or 0 where the path ends

**spawn_ray**(direction, eps=1e-3) → [Ray](camera.md#api-Ray)
:   Ray that leaves the surface, moved by `eps` along the geometric normal so that it does not hit the same surface again

## diff_render.scene.**intersect_triangle**(ray_o, ray_d, corners, valid) <span class="src">scene.py</span> { #api-intersect_triangle .api data-toc-label="intersect_triangle" }

Möller–Trumbore intersection of N rays with one triangle each.

- **Parameter** `ray_o, ray_d` ((N, 3)): Rays
- **Parameter** `corners` ((N, 3, 3)): Triangles
- **Parameter** `valid` ((N, 1) bool): Rays that hit their triangle
- **Returns** → (t, barycentric): Distance (N, 1) and barycentric coordinates (N, 3)
