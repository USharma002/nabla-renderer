# Meshes

## Description

A `Mesh` holds its triangles as indices into shared arrays. `faces` lists three vertices for each triangle. Each vertex has a normal and texture coordinates, and `position_index` gives its position.

Vertices and positions are separate because a corner can have several normals, one for each face that meets there. All of them share one position, so moving it moves every face and the mesh stays closed.

<div class="row">
<figure class="diagram">
<svg class="dg" role="img" viewBox="0 0 280 210" aria-label="The corner of a cube: one position, and three vertices whose normals are perpendicular to the three faces.">
  <g style="fill: var(--accent); stroke: var(--page); stroke-width: 2.5; stroke-linejoin: round">
    <path fill-opacity="0.14" d="M140 105 L70 70 L140 35 L210 70 Z"/>
    <path fill-opacity="0.28" d="M140 105 L70 70 V150 L140 185 Z"/>
    <path fill-opacity="0.45" d="M140 105 L210 70 V150 L140 185 Z"/>
  </g>
  <g class="warn" marker-end="url(#dg-arrow-warn)">
    <path d="M140 105 V50"/>
    <path d="M140 105 L92 129"/>
    <path d="M140 105 L188 129"/>
  </g>
  <circle cx="140" cy="105" r="6" style="stroke: var(--page); stroke-width: 1.5"/>
  <text text-anchor="middle" x="140" y="24">vertex 0</text>
  <text text-anchor="end" x="62" y="124">vertex 1</text>
  <text x="218" y="124">vertex 2</text>
</svg>
<figcaption>At this corner, three vertices with different normals share one position.</figcaption>
</figure>
<figure class="diagram">
<svg class="dg" role="img" viewBox="0 0 290 210" aria-label="A face refers to vertices, and position_index maps each vertex to a position.">
  <g class="code" text-anchor="end">
    <text x="100" y="42">faces</text>
    <text x="100" y="108">position_index</text>
    <text x="100" y="174">positions</text>
  </g>
  <g style="fill: none; stroke: var(--muted); stroke-width: 1.2">
    <path d="M148 50 L196 91 M172 50 L268 91"/>
    <path d="M196 116 L179 157 M220 116 L184 157 M244 116 L189 157 M268 116 L232 157"/>
  </g>
  <path class="acc" d="M124 50 V91"/>
  <path class="acc" d="M124 116 L131 157 M148 116 L136 157 M172 116 L141 157"/>
  <g class="cls">
    <rect x="112" y="26" width="24" height="24"/>
    <rect x="136" y="26" width="24" height="24"/>
    <rect x="160" y="26" width="24" height="24"/>
    <rect x="184" y="92" width="24" height="24"/>
    <rect x="208" y="92" width="24" height="24"/>
    <rect x="232" y="92" width="24" height="24"/>
    <rect x="256" y="92" width="24" height="24"/>
    <rect x="160" y="158" width="48" height="24"/>
    <rect x="208" y="158" width="48" height="24"/>
  </g>
  <g style="fill: var(--active); stroke: var(--accent); stroke-width: 1.8">
    <rect x="112" y="26" width="24" height="24"/>
    <rect x="112" y="92" width="24" height="24"/>
    <rect x="136" y="92" width="24" height="24"/>
    <rect x="160" y="92" width="24" height="24"/>
    <rect x="112" y="158" width="48" height="24"/>
  </g>
  <g text-anchor="middle">
    <text x="124" y="42">0</text><text x="148" y="42">3</text><text x="172" y="42">6</text>
    <text x="124" y="108">0</text><text x="148" y="108">0</text><text x="172" y="108">0</text><text x="196" y="108">1</text><text x="220" y="108">1</text><text x="244" y="108">1</text><text x="268" y="108">2</text>
    <text x="136" y="174">x y z</text><text x="184" y="174">x y z</text><text x="232" y="174">x y z</text>
  </g>
</svg>
<figcaption>In the arrays, vertices 0, 1 and 2 point to position 0.</figcaption>
</figure>
</div>

| Field | Shape | Meaning |
|---|---|---|
| `faces` | (F, 3) | Vertices of each triangle |
| `position_index` | (V,) | Position of each vertex |
| `positions` | (P, 3) | Points in space |
| `normals` | (V, 3) or None | Shading normals |
| `texcoords` | (V, 2) | Texture coordinates |

The material belongs to the mesh too: `albedo`, `emission`, `roughness` and `ior` have one value for the mesh or one for each triangle.

## Normals

If `normals` is `None`, they follow from the positions: the average of the triangle normals \(n_t\) around the vertex, weighted by the angle \(\theta_t\) of each triangle there.

$$
n = \frac{\sum_t \theta_t\, n_t}{\lVert \sum_t \theta_t\, n_t \rVert}
$$

The shading then changes with the shape during an optimization.

## Creating a mesh

`Mesh.from_trimesh` converts a [`trimesh`](https://trimesh.org/) object:

```python
import trimesh
from diff_render import Mesh, Scene

sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.5)

scene = Scene()
scene.add_mesh(Mesh.from_trimesh(sphere, "cuda", albedo=[0.8, 0.2, 0.2]), "ball")
```

## Reference

`diff_render/mesh.py` · API: [`Mesh`](../api/mesh.md#api-Mesh), [`vertex_normals`](../api/mesh.md#api-vertex_normals), [all entries](../api/mesh.md)
