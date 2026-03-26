import functools
import torch
import torch.nn as nn
import torch.nn.functional as F
import kornia
import models.archs.arch_util as arch_util

# ==========================================================
# 0. 强化的基础特征提取块 (带通道注意力)
# ==========================================================
class EnhancedResBlock(nn.Module):
    def __init__(self, nf):
        super(EnhancedResBlock, self).__init__()
        self.conv1 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.conv2 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)

        # 简易通道注意力 (Channel Attention) - 涨点利器
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(nf, nf // 4, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(nf // 4, nf, 1, padding=0, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        res = self.act(self.conv1(x))
        res = self.conv2(res)
        res = res * self.ca(res)  # 通道注意力加权
        return x + res


# 辅助函数：堆叠多个 Block
def make_layer(block, num_blocks, **kwarg):
    layers = []
    for _ in range(num_blocks):
        layers.append(block(**kwarg))
    return nn.Sequential(*layers)