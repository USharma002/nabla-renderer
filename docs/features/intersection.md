# Ray intersection

## Description

`Scene.intersect` finds the closest hit of each ray in two steps:

1. **Find the triangle.** A bounding volume hierarchy (BVH) returns its index. This step has no derivative and runs outside of autograd.
2. **Intersect it.** PyTorch computes the hit on that one triangle, so the result is differentiable.

<div class="row">
<figure class="diagram">
<svg class="dg" role="img" viewBox="0 0 320 210" aria-label="A ray passes through one of two boxes and hits a triangle in it. The triangles in the other box are skipped.">
  <rect x="58" y="24" width="250" height="176" style="fill: none; stroke: var(--muted); stroke-width: 1.2"/>
  <rect x="70" y="66" width="96" height="122" style="fill: var(--active); stroke: var(--accent); stroke-width: 1.8"/>
  <rect class="dash" x="194" y="118" width="102" height="70" style="fill: none; stroke: var(--muted); stroke-width: 1.2"/>
  <g class="cls"><path d="M82 176 L112 168 L94 142 Z"/><path d="M82 104 L104 96 L86 76 Z"/></g>
  <g style="fill: var(--side); stroke: var(--muted)"><path d="M206 178 L234 172 L216 146 Z"/><path d="M250 164 L284 154 L264 130 Z"/></g>
  <path d="M114 138 L156 126 L130 84 Z" style="fill: var(--accent)"/>
  <path class="ln" d="M8 150 L118 117.2" marker-end="url(#dg-arrow)"/>
  <path class="ln dash" d="M146 109 L314 59" style="stroke: var(--muted)"/>
  <text x="8" y="170">ray</text>
  <text text-anchor="middle" x="118" y="58">box is hit</text>
  <text class="muted" text-anchor="middle" x="245" y="110">missed, skipped</text>
</svg>
<figcaption>1. Only the triangles in boxes that the ray hits are tested.</figcaption>
</figure>
<figure class="diagram">
<svg class="dg" role="img" viewBox="0 0 320 210" aria-label="A ray hits a triangle with corners v0, v1 and v2 at the point p, at distance t from its origin.">
  <path d="M66 176 L278 188 L206 62 Z" style="fill: var(--active); stroke: var(--accent); stroke-width: 1.8; stroke-linejoin: round"/>
  <g class="dash" style="fill: none; stroke: var(--muted); stroke-width: 1.2"><path d="M184 138 L66 176"/><path d="M184 138 L278 188"/><path d="M184 138 L206 62"/></g>
  <path class="ln" d="M24 44 L180 136" marker-end="url(#dg-arrow)"/>
  <path class="ln" d="M184 138 L172 32" marker-end="url(#dg-arrow)"/>
  <circle cx="24" cy="44" r="3.5"/>
  <circle cx="184" cy="138" r="4.5"/>
  <text class="m" x="18" y="32">o</text>
  <text class="m" x="84" y="68">t</text>
  <text class="m" x="156" y="38">n</text>
  <text class="m" x="194" y="138">p</text>
  <text class="m" x="44" y="184">v₀</text>
  <text class="m" x="284" y="196">v₁</text>
  <text class="m" x="212" y="56">v₂</text>
</svg>
<figcaption>2. The hit point \(p\) is a weighted average of the corners.</figcaption>
</figure>
</div>

The Möller–Trumbore test gives the distance \(t\) and the barycentric weights \(b_0, b_1, b_2\) of the corners. Every attribute of the surface is interpolated with them:

$$
p = \sum_k b_k v_k, \qquad n = \frac{\sum_k b_k n_k}{\lVert \sum_k b_k n_k \rVert}.
$$

Gradients therefore reach the positions, normals and texture coordinates of the mesh.

## When the surface moves

A hit has two points with the same value but different derivatives. `p` stays on the ray. `motion_p` keeps its weights \(b_k\) and moves along with the surface.

<div class="row">
<figure class="diagram">
<svg class="dg" role="img" viewBox="0 0 320 150" aria-label="Before the move, p and motion_p are the same point on the ray.">
  <path class="ln" d="M60 126 L220 46"/>
  <path class="ln" d="M140 10 V81" marker-end="url(#dg-arrow)"/>
  <circle cx="140" cy="86" r="5"/>
  <text x="148" y="20">ray</text>
  <text x="152" y="104"><tspan class="m">p</tspan> = <tspan class="m">motion_p</tspan></text>
</svg>
<figcaption>Before</figcaption>
</figure>
<figure class="diagram">
<svg class="dg" role="img" viewBox="0 0 320 150" aria-label="After the surface moved right, p is still on the ray and motion_p has moved with the surface.">
  <path class="ln dash" d="M60 126 L220 46" style="stroke: var(--muted)"/>
  <path class="ln" d="M110 126 L270 46"/>
  <path class="ln" d="M140 10 V106" marker-end="url(#dg-arrow)"/>
  <path class="acc" d="M144 86 H182" marker-end="url(#dg-arrow-acc)"/>
  <circle cx="140" cy="86" r="4" style="fill: var(--muted)"/>
  <circle cx="140" cy="111" r="5"/>
  <circle cx="190" cy="86" r="5" style="fill: var(--accent)"/>
  <text x="148" y="20">ray</text>
  <text class="m" x="136" y="134">p</text>
  <text class="m" x="200" y="102">motion_p</text>
</svg>
<figcaption>After the surface moves to the right</figcaption>
</figure>
</div>

[Reparameterization](../integrators/reparam.md) and [warped-area sampling](../integrators/warp.md) use `motion_p` to follow moving silhouettes.

## The BVH

The tree is built with the surface area heuristic and rebuilt when the geometry changes. With `cupy` it is traversed by a CUDA kernel, otherwise by PyTorch.

## Reference

`diff_render/scene.py`, `interaction.py`, `bvh.py`, `bvh_cuda.py` · API: [`Scene`](../api/scene.md#api-Scene), [`SurfaceInteraction`](../api/scene.md#api-SurfaceInteraction), [`BVH`](../api/bvh.md#api-BVH)
