import torch
import torch.nn.functional as F

from .utils import dot, normalize


def lookup(texture: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Bilinear lookup of an (H, W, 3) texture at (N, 2) coordinates."""
    # grid_sample expects coordinates in [-1, 1], with v pointing down
    x = 2.0 * uv[:, 0] - 1.0
    y = 1.0 - 2.0 * uv[:, 1]
    grid = torch.stack((x, y), dim=-1)

    color = F.grid_sample(
        texture.permute(2, 0, 1)[None],
        grid[None, None],
        mode="bilinear",
        padding_mode="reflection",
        align_corners=False,
    )
    return color[0, :, 0].T


def apply_textures(textures, mesh_index, uv, albedo):
    """Replace the albedo of hits on textured meshes. `textures` has one entry per mesh."""
    for i, texture in enumerate(textures):
        if texture is None:
            continue

        mask = mesh_index == i
        color = lookup(texture, uv[mask])
        albedo = albedo.index_put((mask,), color)

    return albedo


def apply_normal_maps(normal_maps, mesh_index, uv, normal, tangent, bitangent):
    """Perturb the normal of hits on meshes with a normal map."""
    for i, normal_map in enumerate(normal_maps):
        if normal_map is None:
            continue

        mask = mesh_index == i
        N = normal[mask]
        T = tangent[mask]
        B = bitangent[mask]

        # Gram-Schmidt orthogonalization
        T = normalize(T - N * dot(T, N))
        B = normalize(B - N * dot(B, N) - T * dot(B, T))

        # Colors in [0, 1] -> vectors in [-1, 1]
        local = 2.0 * lookup(normal_map, uv[mask]) - 1.0
        perturbed = T * local[:, 0:1] + B * local[:, 1:2] + N * local[:, 2:3]

        normal = normal.index_put((mask,), normalize(perturbed))

    return normal


def tangent_frame(corners, uvs):
    """Directions in which u and v increase over each triangle."""
    edge1 = corners[:, 1] - corners[:, 0]
    edge2 = corners[:, 2] - corners[:, 0]

    du1, dv1 = (uvs[:, 1] - uvs[:, 0]).split(1, dim=-1)
    du2, dv2 = (uvs[:, 2] - uvs[:, 0]).split(1, dim=-1)

    det = du1 * dv2 - dv1 * du2
    sign = torch.where(det < 0.0, -1.0, 1.0)

    tangent = normalize((edge1 * dv2 - edge2 * dv1) * sign)
    bitangent = normalize((edge2 * du1 - edge1 * du2) * sign)
    return tangent, bitangent
