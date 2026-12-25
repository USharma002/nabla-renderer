import warnings
from dataclasses import dataclass

import numpy as np
import torch

try:
    from . import bvh_cuda
except ImportError:
    bvh_cuda = None

LEAF_SIZE = 4
STACK_SIZE = 64


@dataclass
class Node:
    box_min: np.ndarray
    box_max: np.ndarray

    # Children of an inner node
    left: int = -1
    right: int = -1

    # Range of triangles of a leaf
    start: int = -1
    count: int = 0


def surface_area(box_min, box_max):
    x, y, z = (box_max - box_min).T
    return x * y + y * z + z * x


class BVH:
    """Bounding volume hierarchy, built with the surface area heuristic (SAH)."""

    def __init__(self, triangles: torch.Tensor):
        self.triangles = triangles.detach().clone()

        corners = self.triangles.cpu().numpy()
        self._tri_min = corners.min(axis=1)
        self._tri_max = corners.max(axis=1)
        self._centroids = corners.mean(axis=1)

        # Build the tree
        self._nodes = []
        self._leaf_triangles = []
        self._build(np.arange(len(corners)))

        # Convert the nodes to tensors for traversal
        def to_tensor(values, dtype):
            return torch.tensor(np.array(values), dtype=dtype, device=triangles.device)

        self.box_min = to_tensor([node.box_min for node in self._nodes], torch.float32)
        self.box_max = to_tensor([node.box_max for node in self._nodes], torch.float32)
        self.left = to_tensor([node.left for node in self._nodes], torch.int32)
        self.right = to_tensor([node.right for node in self._nodes], torch.int32)
        self.start = to_tensor([node.start for node in self._nodes], torch.int32)
        self.count = to_tensor([node.count for node in self._nodes], torch.int32)
        self.leaf_triangles = to_tensor(self._leaf_triangles, torch.int32)

    def _build(self, triangles) -> int:
        """Build the node for the given triangles and return its index."""
        index = len(self._nodes)
        node = Node(
            box_min=self._tri_min[triangles].min(axis=0),
            box_max=self._tri_max[triangles].max(axis=0),
        )
        self._nodes.append(node)

        if len(triangles) <= LEAF_SIZE:
            node.start = len(self._leaf_triangles)
            node.count = len(triangles)
            self._leaf_triangles.extend(triangles.tolist())
            return index

        left, right = self._split(triangles)
        node.left = self._build(left)
        node.right = self._build(right)
        return index

    def _split(self, triangles):
        """Find the split with the lowest SAH cost."""
        num_left = np.arange(1, len(triangles))
        num_right = num_left[::-1]

        best_cost = np.inf
        best_split = None

        for axis in range(3):
            order = triangles[np.argsort(self._centroids[triangles, axis])]
            tri_min = self._tri_min[order]
            tri_max = self._tri_max[order]

            # Boxes that grow from the left
            left_min = np.minimum.accumulate(tri_min)
            left_max = np.maximum.accumulate(tri_max)
            left_area = surface_area(left_min, left_max)[:-1]

            # Boxes that grow from the right
            right_min = np.minimum.accumulate(tri_min[::-1])[::-1]
            right_max = np.maximum.accumulate(tri_max[::-1])[::-1]
            right_area = surface_area(right_min, right_max)[1:]

            cost = left_area * num_left + right_area * num_right
            i = np.argmin(cost)

            if cost[i] < best_cost:
                best_cost = cost[i]
                best_split = order[:i + 1], order[i + 1:]

        return best_split

    def intersect(self, ray_o, ray_d) -> torch.Tensor:
        """Index of the closest triangle for each ray, or -1."""
        global bvh_cuda

        if bvh_cuda is not None and ray_o.is_cuda:
            try:
                return bvh_cuda.intersect(self, ray_o, ray_d)
            except Exception as error:
                warnings.warn(f"CUDA BVH failed, using PyTorch instead: {error}")
                bvh_cuda = None

        return self._intersect_torch(ray_o, ray_d)

    def _intersect_torch(self, ray_o, ray_d):
        num_rays = len(ray_o)
        device = ray_o.device

        safe_d = torch.where(ray_d >= 0, ray_d + 1e-8, ray_d - 1e-8)
        inv_d = 1.0 / safe_d

        best_t = torch.full((num_rays,), 1e6, device=device)
        best_triangle = torch.full((num_rays,), -1, device=device)

        # Every ray has its own stack, which starts with the root node
        stack = torch.zeros(num_rays, STACK_SIZE, dtype=torch.long, device=device)
        stack_size = torch.ones(num_rays, dtype=torch.long, device=device)
        active = torch.arange(num_rays, device=device)

        while len(active) > 0:
            # Pop a node
            stack_size[active] -= 1
            node = stack[active, stack_size[active]]

            # Intersect its box
            t1 = (self.box_min[node] - ray_o[active]) * inv_d[active]
            t2 = (self.box_max[node] - ray_o[active]) * inv_d[active]
            t_near = torch.minimum(t1, t2).amax(dim=-1)
            t_far = torch.maximum(t1, t2).amin(dim=-1)
            hit = (t_far >= t_near) & (t_far > 0) & (t_near < best_t[active])

            is_leaf = self.count[node] > 0

            # Leaf: intersect its triangles
            leaf = node[hit & is_leaf]
            leaf_rays = active[hit & is_leaf]

            for i in range(LEAF_SIZE):
                has_triangle = i < self.count[leaf]
                rays = leaf_rays[has_triangle]
                triangle = self.leaf_triangles[self.start[leaf[has_triangle]] + i].long()

                t = self._intersect_triangles(ray_o[rays], ray_d[rays], triangle)
                closer = t < best_t[rays]
                best_t[rays[closer]] = t[closer]
                best_triangle[rays[closer]] = triangle[closer]

            # Inner node: push its children
            inner = node[hit & ~is_leaf]
            rays = active[hit & ~is_leaf]
            stack[rays, stack_size[rays]] = self.right[inner].long()
            stack[rays, stack_size[rays] + 1] = self.left[inner].long()
            stack_size[rays] += 2

            active = active[stack_size[active] > 0]

        return best_triangle

    def _intersect_triangles(self, ray_o, ray_d, triangle):
        """Moller-Trumbore. Returns the distance, or infinity for a miss."""
        v0, v1, v2 = self.triangles[triangle].unbind(dim=1)
        e1 = v1 - v0
        e2 = v2 - v0
        s = ray_o - v0

        h = torch.linalg.cross(ray_d, e2)
        q = torch.linalg.cross(s, e1)
        det = (e1 * h).sum(-1)

        u = (s * h).sum(-1) / det
        v = (ray_d * q).sum(-1) / det
        t = (e2 * q).sum(-1) / det

        is_parallel = det.abs() <= 1e-12
        is_inside = (u >= 0) & (v >= 0) & (u + v <= 1)
        hit = ~is_parallel & is_inside & (t > 1e-4)
        return torch.where(hit, t, torch.inf)
