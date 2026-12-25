# Textures API

N is the number of hits.

## diff_render.texture.**lookup**(texture, uv) <span class="src">texture.py</span> { #api-lookup .api data-toc-label="lookup" }

Bilinear lookup.

- **Parameter** `texture` ((H, W, 3)): Image
- **Parameter** `uv` ((N, 2)): Texture coordinates
- **Returns** → Tensor (N, 3)

## diff_render.texture.**apply_textures**(textures, mesh_index, uv, albedo) <span class="src">texture.py</span> { #api-apply_textures .api data-toc-label="apply_textures" }

Replaces the albedo of hits on meshes with a texture.

- **Parameter** `textures` (list): One image or `None` for each mesh
- **Parameter** `mesh_index` ((N,) int): Mesh of each hit
- **Parameter** `uv` ((N, 2)): Texture coordinates
- **Parameter** `albedo` ((N, 3)): Albedo without textures
- **Returns** → Tensor (N, 3)

## diff_render.texture.**apply_normal_maps**(normal_maps, mesh_index, uv, normal, tangent, bitangent) <span class="src">texture.py</span> { #api-apply_normal_maps .api data-toc-label="apply_normal_maps" }

Perturbs the normals of hits on meshes with a normal map.

- **Parameter** `normal_maps` (list): One image or `None` for each mesh
- **Parameter** `mesh_index` ((N,) int): Mesh of each hit
- **Parameter** `uv` ((N, 2)): Texture coordinates
- **Parameter** `normal, tangent, bitangent` ((N, 3)): Surface frame
- **Returns** → Tensor (N, 3)

## diff_render.texture.**tangent_frame**(corners, uvs) <span class="src">texture.py</span> { #api-tangent_frame .api data-toc-label="tangent_frame" }

Directions in which u and v increase over each triangle.

- **Parameter** `corners` ((N, 3, 3)): Corner positions
- **Parameter** `uvs` ((N, 3, 2)): Corner texture coordinates
- **Returns** → (tangent, bitangent)
