import math

import torch
from torch import nn


def get_eca_kernel_size(channels: int, gamma: float = 2.0, b: float = 1.0, minimum: int = 3) -> int:
    if channels <= 0:
        return minimum
    k = int(abs((math.log2(channels) / gamma) + (b / gamma)))
    if k % 2 == 0:
        k += 1
    if minimum % 2 == 0:
        minimum += 1
    return max(k, minimum)


class ECALayer(nn.Module):
    """Efficient Channel Attention."""

    def __init__(self, channels: int, adaptive_k: bool = True, k_size: int = 3, gamma: float = 2.0, b: float = 1.0):
        super().__init__()
        if adaptive_k:
            k_size = get_eca_kernel_size(channels, gamma=gamma, b=b)
        elif k_size % 2 == 0:
            k_size += 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x)
        y = y.squeeze(-1).transpose(-1, -2)
        y = self.conv(y)
        y = self.sigmoid(y)
        y = y.transpose(-1, -2).unsqueeze(-1)
        return x * y.expand_as(x)
