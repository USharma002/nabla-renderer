# BVH API

## *class* diff_render.bvh.**BVH**(triangles) <span class="src">bvh.py</span> { #api-BVH .api data-toc-label="BVH" }

Bounding volume hierarchy over a set of triangles. See [Ray intersection](../features/intersection.md).

*field* **triangles** : (F, 3, 3)
:   The triangles that the tree was built for

*field* **box_min, box_max** : (nodes, 3)
:   Bounding boxes

*field* **left, right** : (nodes,)
:   Children of inner nodes, -1 for leaves

*field* **start, count** : (nodes,)
:   Range of a leaf in `leaf_triangles`

*field* **leaf_triangles** : (F,)
:   Triangle indices, ordered by leaf

**intersect**(ray_o, ray_d) → (N,)
:   Index of the closest triangle for each ray, or -1. Uses CUDA if possible.

## diff_render.bvh_cuda.**intersect**(bvh, ray_o, ray_d) <span class="src">bvh_cuda.py</span> { #api-intersect .api data-toc-label="intersect" }

The same traversal as a CUDA kernel. Requires `cupy`.
