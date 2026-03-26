import torch
import torch.nn as nn
import torch.nn.functional as F


class AdvancedDepthPhysicalFusion(nn.Module):
    def __init__(self, in_channels):
        super(AdvancedDepthPhysicalFusion, self).__init__()
        self.in_channels = in_channels

        # 1. 颜色特征映射 (保持你的设计)
        self.proj_CT = nn.Sequential(
            nn.Conv2d(3, in_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(in_channels),  # 推荐在底层视觉任务中用 IN 替代 BN
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        )

        # 2. 细节提取 (保持你的设计)
        self.extract_detail = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(in_channels),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # ==========================================
        # 创新点 1: 动态空间衰减系数生成网络 (Dynamic Beta)
        # ==========================================
        # 输入：当前特征 + 深度图 -> 输出：空间变化的 beta 图
        self.dynamic_beta_net = nn.Sequential(
            nn.Conv2d(in_channels + 1, in_channels // 2, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(in_channels // 2, in_channels, kernel_size=3, padding=1),
            nn.Softplus()  # 确保 beta 严格为正
        )

        # ==========================================
        # 创新点 2: 深度引导的空间特征调制 (Depth-Guided SFT)
        # ==========================================
        # 利用衰减图 A 和当前特征，生成颜色特征的调制参数
        self.sft_condition = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.sft_gamma = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.sft_kappa = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)

        # 零初始化残差增益，保证训练初期稳定性
        nn.init.constant_(self.sft_gamma.weight, 0)
        nn.init.constant_(self.sft_gamma.bias, 0)
        nn.init.constant_(self.sft_kappa.weight, 0)
        nn.init.constant_(self.sft_kappa.bias, 0)

        # 最后的融合层
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        )

    def forward(self, feat, I_CT, depth_map):
        target_size = feat.shape[2:]

        # 对齐空间分辨率
        I_CT_resized = F.interpolate(I_CT, size=target_size, mode='bilinear', align_corners=False)
        depth_resized = F.interpolate(depth_map, size=target_size, mode='bilinear', align_corners=False)

        # 提取基础特征
        F_CT = self.proj_CT(I_CT_resized)
        F_detail = self.extract_detail(feat)

        # ==========================================
        # 步骤 A: 计算动态物理衰减图
        # ==========================================
        # 拼接特征与深度，让网络感知局部内容和深度信息
        feat_depth_cat = torch.cat([feat, depth_resized], dim=1)

        # 预测空间变化的 beta 图: [B, C, H', W']
        beta_spatial = self.dynamic_beta_net(feat_depth_cat)

        # 物理透射率公式: t(x) = exp(-beta(x) * d(x))
        transmission = torch.exp(-beta_spatial * depth_resized)
        A = 1.0 - transmission  # 衰减补偿需求图

        # ==========================================
        # 步骤 B: 深度引导的 SFT 调制
        # ==========================================
        # 使用特征和物理衰减需求 A，共同决定如何提取颜色特征
        sft_cond_input = torch.cat([feat, A], dim=1)
        cond_feat = self.sft_condition(sft_cond_input)

        # 生成空间调制参数
        gamma = self.sft_gamma(cond_feat)
        kappa = self.sft_kappa(cond_feat)

        # 对颜色特征进行自适应调制
        F_CT_modulated = F_CT * (1.0 + gamma) + kappa

        # ==========================================
        # 步骤 C: 最终融合
        # ==========================================
        # 将被深度和特征精确调制的颜色补偿图，与原始特征和细节相加
        # 并在通道维度进行深度融合，打破线性组合的限制
        fused_cat = torch.cat([transmission * feat + F_detail, F_CT_modulated], dim=1)
        out_feat = self.fusion_conv(fused_cat)

        # 引入全局残差，保障梯度流通
        return out_feat + feat