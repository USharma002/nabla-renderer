# Textures and normal maps

## Description

A mesh can have a `texture`, which replaces its albedo, and a `normal_map`, which perturbs its shading normal. Both are plain `(H, W, 3)` tensors with values in \([0, 1]\), and both can be optimized like any other parameter:

```python
[texture] = scene.parameters().optimize(["planet.texture"])
```

Lookups are bilinear, so each hit sends its gradient to the four texels around it.

## Normal maps

A texel \(c\) stores a direction \(d = 2c - 1\) in the tangent space of the surface. The tangent \(T\) and bitangent \(B\) are the directions in which \(u\) and \(v\) increase, made orthogonal to the normal \(N\). The new normal is

$$
n = \frac{d_x T + d_y B + d_z N}{\lVert d_x T + d_y B + d_z N \rVert}.
$$

## Renders

<div class="row">
<figure>
<div class="compare">
<img alt="Initial" src="../images/planet_initial.jpg"/>
<img alt="Result" src="../images/planet_final.jpg"/>
<img alt="Target" src="../images/planet_target.jpg"/>
</div>
<figcaption>Texture: the planet starts as Mars and becomes Earth.</figcaption>
</figure>
<figure>
<div class="compare">
<img alt="Initial" src="../images/steps_initial.jpg"/>
<img alt="Result" src="../images/steps_final.jpg"/>
<img alt="Target" src="../images/steps_target.jpg"/>
</div>
<figcaption>Normal map of the floor, optimized from a flat one. Brightened.</figcaption>
</figure>
</div>

## Reference

`diff_render/texture.py` · API: [Textures](../api/textures.md)
