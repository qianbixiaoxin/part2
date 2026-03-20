import torch
import torch.nn as nn
import torch.nn.functional as F


class RetinexDecomposition(nn.Module):
    """
    步骤 1: Retinex 分解
    将低光照图像分解为光照图 (Illumination, L) 和 反射图 (Reflection, R)
    """

    def __init__(self, in_channels=3, num_features=32):
        super().__init__()

        self.illumination_net = nn.Sequential(
            nn.Conv2d(in_channels, num_features, 3, padding=1, padding_mode='reflect'),
            nn.ReLU(),
            nn.Conv2d(num_features, 1, 3, padding=1, padding_mode='reflect'),
            nn.Sigmoid()
        )

    def forward(self, I_low):
        L = self.illumination_net(I_low)
        # 根据 Retinex 理论: I = L * R, 所以 R = I / L
        R = I_low / (L + 1e-6)
        return L, R


class ReflectionGuidedAttention(nn.Module):
    """
    步骤 3: 反射图引导的注意力机制
    利用反射图 R 包含的物体本质色彩和纹理属性，来引导特征图的通道和空间注意力
    """

    def __init__(self, channels):
        super().__init__()

        self.r_conv = nn.Sequential(
            nn.Conv2d(3, channels, 1),
            nn.ReLU()
        )

        # 通道注意力
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 8, 1),
            nn.ReLU(),
            nn.Conv2d(channels // 8, channels, 1),
            nn.Sigmoid()
        )

        # 空间注意力
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, padding_mode='reflect'),
            nn.Sigmoid()
        )

    def forward(self, x, R):
        # 提取反射图特征
        r_feat = self.r_conv(R)

        # 通道注意力 (融合了原特征 x 和 反射图特征 r_feat)
        ca = self.channel_att(x + r_feat)

        # 空间注意力 (计算特征 x 的最大值和平均值)
        max_pool = torch.max(x, dim=1, keepdim=True)[0]
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        sa = self.spatial_att(torch.cat([max_pool, avg_pool], dim=1))

        return x * ca * sa


class RACM(nn.Module):
    """
    RACM (即原代码中的 RetinexColorCorrectionNet)
    完整的色彩矫正网络
    """

    def __init__(self, in_channels=3, num_features=32):
        super().__init__()

        self.retinex = RetinexDecomposition(in_channels, num_features)

        # 步骤 2: 特征提取
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(in_channels, num_features, 3, padding=1, padding_mode='reflect'),
            nn.ReLU(),
            nn.Conv2d(num_features, num_features, 3, padding=1, padding_mode='reflect'),
            nn.ReLU()
        )

        self.attention = ReflectionGuidedAttention(num_features)

        # 步骤 4: 色彩矫正/重建
        self.color_correction = nn.Sequential(
            nn.Conv2d(num_features, num_features, 3, padding=1, padding_mode='reflect'),
            nn.ReLU(),
            nn.Conv2d(num_features, in_channels, 3, padding=1, padding_mode='reflect'),
            nn.Sigmoid()  # 输出范围被限制在 [0, 1] 之间
        )

    def forward(self, I_low):
        # 1. 将原图分解为光照 L 和 反射 R
        L, R = self.retinex(I_low)

        # 2. 提取原图的基础特征
        features = self.feature_extractor(I_low)

        # 3. 用反射图 R 去引导增强基础特征
        enhanced_features = self.attention(features, R)

        # 4. 解码输出矫正后的 RGB 图像
        I_corrected = self.color_correction(enhanced_features)
        return I_corrected