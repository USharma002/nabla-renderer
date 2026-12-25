# Choosing an integrator

| What you optimize | Integrator |
|---|---|
| Albedo, roughness, emission, textures or normal maps, at a small size | [`PathTracer`](../integrators/path.md) |
| The same, but memory runs out | [`PRBPathTracer`](../integrators/prb.md) |
| Index of refraction | [`PathTracer`](../integrators/path.md) |
| Position or shape of an object | [`WarpPathTracer`](../integrators/warp.md) or [`ReparamPathTracer`](../integrators/reparam.md) |
| Vertex normals | [`PathTracer`](../integrators/path.md) or [`PRBPathTracer`](../integrators/prb.md) |

Start with `PathTracer`. It is the easiest to use, since `loss.backward()` just works, and it is faster than path replay as long as it fits into memory.

| | AD | PRB | RB | Reparam | Warp |
|---|---|---|---|---|---|
| Materials, textures, lights | Yes | Yes | Yes | Yes | Yes |
| Moving silhouettes and shadows | No | No | No | Yes, biased | Yes, biased |
| Memory grows with depth | Yes | No | No | Yes | Yes |
| Memory grows with samples | Yes | Slightly | No | Yes | Yes |
| Time by depth | Linear | Linear | Quadratic | Linear | Linear |
| Extra rays per segment | 0 | 0 | 0 | 4 | 8 |

`RBPathTracer` is mainly there to study: for materials, path replay gives the same gradient without the extra paths.

The two boundary integrators are about equally accurate in the [tests](checking-gradients.md): the magnitude of the gradient is closer with `WarpPathTracer`, while `ReparamPathTracer` takes about half the time. Both need enough memory for the complete autodiff graph, so use few samples and a low resolution, or [accumulate the gradient](../integrators/path.md#memory) over several calls.
