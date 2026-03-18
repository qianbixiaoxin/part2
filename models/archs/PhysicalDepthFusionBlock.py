import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicalDepthFusionBlock(nn.Module):
    def __init__(self, in_channels):
        """
        基于深度图和大气/水下物理衰减模型的特征融合模块

        参数:
            in_channels (int): 输入待增强特征的通道数 (例如 16, 32, 64)
        """
        super(PhysicalDepthFusionBlock, self).__init__()
        self.in_channels = in_channels

        # 1. 颜色补偿图映射层: 将 3 通道的 I_CT 映射到目标特征通道数
        self.proj_CT = nn.Sequential(
            nn.Conv2d(3, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        )

        # 2. 细节提取层 (对应论文的 D_c): 提取高频细节，防止融合后变模糊
        # 这里用一个简单的残差卷积来模拟局部高频细节的提取
        self.extract_detail = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # 3. 物理衰减系数 Beta (\beta)
        # 初始化为 1.0，形状为 (1, C, 1, 1)，允许不同通道学习到不同的衰减率
        # 完美契合水下/低照度成像中不同波长(颜色)光线衰减程度不同的物理先验
        self.beta = nn.Parameter(torch.ones(1, in_channels, 1, 1))

        # 可选：最后的一个融合后处理层，用来平滑特征
        self.fusion_conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)

    def forward(self, feat, I_CT, depth_map):
        """
        输入:
            feat: 待增强的多尺度特征图, shape (B, C, H', W')
            I_CT: 颜色补偿图, shape (B, 3, H, W)
            depth_map: 深度图, shape (B, 1, H, W)，值域应在 [0, 1]，0表示近，1表示远
        输出:
            out_feat: 融合增强后的特征图, shape (B, C, H', W')
        """
        # 获取目标尺度大小
        target_size = feat.shape[2:]  # (H', W')

        # === 步骤 1: 空间尺度对齐 ===
        # 将 I_CT 和 depth_map 下采样到与 feat 相同的分辨率
        I_CT_resized = F.interpolate(I_CT, size=target_size, mode='bilinear', align_corners=False)
        depth_resized = F.interpolate(depth_map, size=target_size, mode='bilinear', align_corners=False)

        # === 步骤 2: 特征映射与细节提取 ===
        F_CT = self.proj_CT(I_CT_resized)  # 颜色先验特征 (B, C, H', W')
        F_detail = self.extract_detail(feat)  # 当前特征的局部细节 (B, C, H', W')

        # === 步骤 3: 物理衰减权重计算 (Atmospheric Scattering Model) ===
        # 限制 beta 必须大于 0 (物理意义上衰减系数不能为负)
        beta_positive = F.softplus(self.beta)

        # 透射率 t(x) = exp(-beta * d(x))
        # 通道广播机制：(B, 1, H', W') * (1, C, 1, 1) -> (B, C, H', W')
        transmission = torch.exp(-beta_positive * depth_resized)

        # 衰减图 A(x) = 1 - t(x)
        # 深度越大 (越远)，t 越接近 0，A 越接近 1 (表示严重衰减，需要大量补偿)
        A = 1.0 - transmission

        # === 步骤 4: 最大衰减图引导融合 (对应论文 Eq. 9) ===
        # 公式: F_out = F_detail + A * F_CT + (1 - A) * feat
        # 解释：
        #   - 在远景/衰减严重的区域 (A接近1): 强依赖颜色先验特征 F_CT
        #   - 在近景/衰减轻微的区域 (A接近0): 保留原图特征 feat
        #   - F_detail 始终补充结构细节
        fused_feat = F_detail + A * F_CT + transmission * feat

        # 最后的特征平滑
        out_feat = self.fusion_conv(fused_feat)

        return out_feat


# ================= 测试代码 =================
# if __name__ == "__main__":
#     B, C = 2, 32  # Batch size=2, 特征通道数=32
#     H, W = 256, 256  # 原图分辨率
#     H_feat, W_feat = 64, 64  # 特征图分辨率 (原图的 1/4)
#
#     # 模拟输入数据
#     dummy_feat = torch.rand(B, C, H_feat, W_feat)  # FFT增强后提取的中间层特征
#     dummy_I_CT = torch.rand(B, 3, H, W)  # 第一阶段得到的颜色补偿图
#     dummy_depth = torch.rand(B, 1, H, W)  # 预训练模型生成的深度图 (0~1)
#
#     # 实例化模块并前向传播
#     fusion_block = PhysicalDepthFusionBlock(in_channels=C)
#     output_feat = fusion_block(dummy_feat, dummy_I_CT, dummy_depth)
#
#     print(f"输入特征维度: {dummy_feat.shape}")
#     print(f"I_CT维度: {dummy_I_CT.shape}")
#     print(f"深度图维度: {dummy_depth.shape}")
#     print(f"融合后特征维度: {output_feat.shape}")
    # 预期输出特征维度: (2, 32, 64, 64)