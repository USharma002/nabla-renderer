import torch
import torch.nn.functional as F

from .utils import normalize


def sample_textures(hit_uv, tex_idx, textures, base_color):
    """Sample the texture assigned to each hit."""
    for i, texture in enumerate(textures):
        # Create a mask for the current texture index
        mask = tex_idx == i
        if not mask.any():
            continue

        # Sample the texture using grid sampling
        grid = (hit_uv[mask] * 2 - 1).view(1, 1, -1, 2)
        grid[..., 1] *= -1  # Flip V to match standard UV mapping
        texture = texture.permute(2, 0, 1).unsqueeze(0)

        color = F.grid_sample(texture, grid, mode="bilinear",
                              padding_mode="reflection", align_corners=False)
        sampled_color = color.squeeze(0).squeeze(1).T
        base_color = torch.where(mask.unsqueeze(-1), sampled_color, base_color)

    return base_color


def sample_normal_maps(
        hit_uv: torch.Tensor,
        norm_idx: torch.Tensor,
        normal_maps: list[torch.Tensor],
        base_normal: torch.Tensor,
        hit_T: torch.Tensor,
        hit_B: torch.Tensor,
    ) -> torch.Tensor:
    
    """Sample normal maps and transform them from tangent to world space."""
    for i, normal_map in enumerate(normal_maps):

        # Create a mask for the current normal map index
        mask = norm_idx == i
        if not mask.any():
            continue

        # Sample the normal map using grid sampling
        grid = (hit_uv[mask] * 2 - 1).view(1, 1, -1, 2)
        grid[..., 1] *= -1  # Flip V to match standard UV mapping
        normal_map = normal_map.permute(2, 0, 1).unsqueeze(0)

        n = F.grid_sample(normal_map, grid, mode="bilinear",
                           padding_mode="reflection", align_corners=False)
        n = 2 * n.squeeze(0).squeeze(1).T - 1  # [0,1] -> [-1,1]

        # Transform the sampled normals from tangent space to world space
        N = base_normal[mask]
        T = hit_T[mask]
        B = hit_B[mask]
        
        # Orthogonalize T and B with respect to N (Gram-Schmidt)
        T = normalize(T - N * (T * N).sum(-1, keepdim=True))
        B = normalize(B - N * (B * N).sum(-1, keepdim=True) - T * (B * T).sum(-1, keepdim=True))

        sampled_normal = normalize(T * n[..., 0:1] + B * n[..., 1:2] + N * n[..., 2:3])
        base_normal = torch.where(mask.unsqueeze(-1), sampled_normal, base_normal)

    return base_normal