"""CUDA version of the BVH traversal (requires cupy)."""
import functools

import cupy as cp
import torch

KERNEL = r'''
extern "C" __global__
void bvh_intersect_kernel(
    const float3* __restrict__ ray_o,
    const float3* __restrict__ ray_d,
    const float3* __restrict__ box_min,
    const float3* __restrict__ box_max,
    const int* __restrict__ left_child,
    const int* __restrict__ right_child,
    const int* __restrict__ tri_start,
    const int* __restrict__ tri_count,
    const int* __restrict__ leaf_tris,
    const float3* __restrict__ vertices,
    long long* __restrict__ out_idx,
    int R
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= R) return;

    float3 o = ray_o[idx];
    float3 d = ray_d[idx];
    float3 inv_d = make_float3(
        1.0f / (d.x + (d.x >= 0.0f ? 1e-8f : -1e-8f)),
        1.0f / (d.y + (d.y >= 0.0f ? 1e-8f : -1e-8f)),
        1.0f / (d.z + (d.z >= 0.0f ? 1e-8f : -1e-8f))
    );

    int stack[64];
    int ptr = 0;
    stack[ptr++] = 0;

    float best_t = 1e6f;
    long long best_idx = -1;

    while (ptr > 0) {
        int node_id = stack[--ptr];
        float3 bmin = box_min[node_id];
        float3 bmax = box_max[node_id];

        // Compute intersection of ray with AABB
        float t1x = (bmin.x - o.x) * inv_d.x;
        float t2x = (bmax.x - o.x) * inv_d.x;
        float t1y = (bmin.y - o.y) * inv_d.y;
        float t2y = (bmax.y - o.y) * inv_d.y;
        float t1z = (bmin.z - o.z) * inv_d.z;
        float t2z = (bmax.z - o.z) * inv_d.z;

        float tnear = fmaxf(fmaxf(fminf(t1x, t2x), fminf(t1y, t2y)), fminf(t1z, t2z));
        float tfar  = fminf(fminf(fmaxf(t1x, t2x), fmaxf(t1y, t2y)), fmaxf(t1z, t2z));

        // If the ray intersects the bounding box, check for triangles or traverse children
        if (tfar >= tnear && tfar > 0.0f && tnear < best_t) {
            int cnt = tri_count[node_id];
            if (cnt > 0) {
                int st = tri_start[node_id];
                for (int s = 0; s < cnt; ++s) {
                    int tri_id = leaf_tris[st + s];
                    float3 tv0 = vertices[3 * tri_id + 0];
                    float3 tv1 = vertices[3 * tri_id + 1];
                    float3 tv2 = vertices[3 * tri_id + 2];

                    float3 e1 = make_float3(tv1.x - tv0.x, tv1.y - tv0.y, tv1.z - tv0.z);
                    float3 e2 = make_float3(tv2.x - tv0.x, tv2.y - tv0.y, tv2.z - tv0.z);

                    float3 h = make_float3(
                        d.y * e2.z - d.z * e2.y,
                        d.z * e2.x - d.x * e2.z,
                        d.x * e2.y - d.y * e2.x
                    );
                    float a = e1.x * h.x + e1.y * h.y + e1.z * h.z;
                    if (fabsf(a) < 1e-12f) continue;

                    float f = 1.0f / a;
                    float3 sv = make_float3(o.x - tv0.x, o.y - tv0.y, o.z - tv0.z);
                    float u = f * (sv.x * h.x + sv.y * h.y + sv.z * h.z);
                    if (u < 0.0f || u > 1.0f) continue;

                    float3 q = make_float3(
                        sv.y * e1.z - sv.z * e1.y,
                        sv.z * e1.x - sv.x * e1.z,
                        sv.x * e1.y - sv.y * e1.x
                    );
                    float v = f * (d.x * q.x + d.y * q.y + d.z * q.z);
                    if (v < 0.0f || u + v > 1.0f) continue;

                    float thit = f * (e2.x * q.x + e2.y * q.y + e2.z * q.z);
                    if (thit > 1e-4f && thit < best_t) {
                        best_t = thit;
                        best_idx = tri_id;
                    }
                }
            } else {
                int lc = left_child[node_id];
                int rc = right_child[node_id];
                if (rc >= 0 && ptr < 64) stack[ptr++] = rc;
                if (lc >= 0 && ptr < 64) stack[ptr++] = lc;
            }
        }
    }

    out_idx[idx] = best_idx;
}
'''


@functools.cache
def load_kernel():
    module = cp.RawModule(code=KERNEL)
    return module.get_function("bvh_intersect_kernel")


def intersect(bvh, ray_o, ray_d):
    """Index of the closest triangle for each ray, or -1."""
    num_rays = len(ray_o)
    out = torch.empty(num_rays, dtype=torch.long, device=ray_o.device)

    tensors = [
        ray_o,
        ray_d,
        bvh.box_min,
        bvh.box_max,
        bvh.left,
        bvh.right,
        bvh.start,
        bvh.count,
        bvh.leaf_triangles,
        bvh.triangles,
        out,
    ]
    args = [cp.asarray(tensor.contiguous()) for tensor in tensors]

    block_size = 256
    num_blocks = (num_rays + block_size - 1) // block_size

    kernel = load_kernel()
    kernel((num_blocks,), (block_size,), (*args, num_rays))
    return out
