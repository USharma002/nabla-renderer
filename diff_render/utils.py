import torch

def normalize(x, dim=-1, eps=1e-6):
    # normalize with a small epsilon to avoid division by zero
    norm = torch.sqrt(torch.sum(x * x, dim=dim, keepdim=True) + eps)
    return x / norm