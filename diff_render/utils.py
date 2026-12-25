import torch


def dot(a, b):
    return (a * b).sum(dim=-1, keepdim=True)


def normalize(x, eps=1e-20):
    # A larger eps would shorten the normals of very small triangles
    length = torch.sqrt(dot(x, x) + eps)
    return x / length
