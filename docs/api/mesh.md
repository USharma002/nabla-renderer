# Meshes API

## *class* diff_render.**Mesh** <span class="src">mesh.py</span> { #api-Mesh .api data-toc-label="Mesh" }

A triangle mesh with F triangles, V vertices and P positions, and its material. See [Meshes](../features/meshes.md).

*field* **faces** : (F, 3) int
:   Vertex indices of each triangle

*field* **positions** : (P, 3)
:   Distinct positions

*field* **position_index** : (V,) int
:   Position of each vertex

*field* **normals** : (V, 3) or None
:   Shading normals. `None` computes them from the positions.

*field* **texcoords** : (V, 2)
:   Texture coordinates

*field* **albedo** : (3,) or (F, 3)
:   Colour

*field* **emission** : (3,) or (F, 3)
:   Emitted radiance

*field* **roughness** : (1,) or (F, 1)
:   Roughness of metallic materials

*field* **ior** : (1,) or (F, 1)
:   Index of refraction of dielectric materials

*field* **bsdf_type** : [BSDFType](bsdf.md#api-BSDFType)
:   Which material model to use

*field* **texture** : (H, W, 3) or None
:   Replaces the albedo

*field* **normal_map** : (H, W, 3) or None
:   Perturbs the shading normal

**from_trimesh**(mesh, device, albedo, emission, roughness, ior, \*\*kwargs) → [Mesh](#api-Mesh)
:   Class method that converts a `trimesh` mesh and merges duplicate positions

    - **Parameter** `mesh` (trimesh.Trimesh): Geometry, with its vertex normals and texture coordinates
    - **Parameter** `device` (str): Where to store the tensors
    - **Parameter** `albedo`: Default (0.8, 0.8, 0.8)
    - **Parameter** `emission`: Default (0, 0, 0)
    - **Parameter** `roughness` (float): Default 1
    - **Parameter** `ior` (float): Default 1.5
    - **Parameter** `**kwargs`: `bsdf_type`, `texture` and `normal_map`

**translate**(offset)
:   Moves the mesh and keeps its normals

*property* **triangles** : (F, 3, 3)
:   Positions of the triangle corners

*property* **corner_normals** : (F, 3, 3)
:   Normals of the triangle corners, given or computed

*property* **corner_texcoords** : (F, 3, 2)
:   Texture coordinates of the triangle corners

## diff_render.mesh.**merge_duplicates**(points) <span class="src">mesh.py</span> { #api-merge_duplicates .api data-toc-label="merge_duplicates" }

Removes duplicate points and keeps the order of the others.

- **Parameter** `points` ((V, 3) array): Points
- **Returns** → (unique, index): The distinct points, and for each input point its index among them

## diff_render.mesh.**triangle_normals**(triangles) <span class="src">mesh.py</span> { #api-triangle_normals .api data-toc-label="triangle_normals" }

Unit normals of triangles.

- **Parameter** `triangles` ((F, 3, 3)): Corner positions
- **Returns** → Tensor (F, 3)

## diff_render.mesh.**vertex_normals**(triangles, faces, num_vertices) <span class="src">mesh.py</span> { #api-vertex_normals .api data-toc-label="vertex_normals" }

Averages the normals of the triangles around each vertex, weighted by their angle.

- **Parameter** `triangles` ((F, 3, 3)): Corner positions
- **Parameter** `faces` ((F, 3) int): Vertex indices
- **Parameter** `num_vertices` (int): Number of vertices
- **Returns** → Tensor (num_vertices, 3)
