import functools
import torch
import torch.nn as nn
import torch.nn.functional as F
import kornia
import models.archs.arch_util as arch_util
from models.archs.SFBlock import *
from models.archs.MinimalColorLossTransfer import MinimalColorLossTransfer
from models.archs.ConEncoder import ColorExtractor
from models.archs.PhysicalDepthFusionBlock import PhysicalDepthFusionBlock
from models.archs.RACM import RACM
from models.archs.AdvancedDepthPhysicalFusion import AdvancedDepthPhysicalFusion
from models.archs.EnhancedResBlock import *


# ==========================================================
# 1. 改进的 SFT 层 (零初始化 + 空间感知)
# ==========================================================
class SFT_Layer(nn.Module):
    def __init__(self, nf=64, para_dim=2):
        super(SFT_Layer, self).__init__()

        # 将标量参数映射为特征向量
        self.param_mlp = nn.Sequential(
            nn.Linear(para_dim, nf // 4),
            nn.LeakyReLU(0.1),
            nn.Linear(nf // 4, nf),
            nn.Sigmoid()
        )

        # 条件卷积：融合 图像特征(空间信息) + 噪声参数(强度信息)
        self.cond_net = nn.Sequential(
            nn.Conv2d(nf * 2, nf, 3, 1, 1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(nf, nf, 3, 1, 1)
        )

        # 生成 Scale 和 Shift
        self.to_gamma = nn.Conv2d(nf, nf, 1, 1, 0)
        self.to_beta = nn.Conv2d(nf, nf, 1, 1, 0)

        # 【关键】零初始化：确保初始状态下由 Identity Mapping 开始
        # 这样不会在训练初期破坏预训练特征
        nn.init.constant_(self.to_gamma.weight, 0)
        nn.init.constant_(self.to_gamma.bias, 0)
        nn.init.constant_(self.to_beta.weight, 0)
        nn.init.constant_(self.to_beta.bias, 0)

    def forward(self, x, params):
        # params: [B, 2] -> 扩展到特征图大小
        b, c, h, w = x.size()

        # 1. 扩充参数维度
        p_feat = self.param_mlp(params)  # [B, nf]
        p_map = p_feat.view(b, c, 1, 1).expand(b, c, h, w)

        # 2. 拼接特征
        combined = torch.cat([x, p_map], dim=1)

        # 3. 生成调制参数
        cond = self.cond_net(combined)
        gamma = self.to_gamma(cond)
        beta = self.to_beta(cond)

        # 4. 仿射变换 (Modulation)
        return x * (1 + gamma) + beta


# ==========================================================
# 2. 支持模式选择的 MoE Block
# ==========================================================
class MoE_Block(nn.Module):
    def __init__(self, nf=64, mode='mixed'):
        super(MoE_Block, self).__init__()
        self.mode = mode

        # 专家 A (Gaussian/Structure): 简单的残差块，处理全局或加性噪声
        self.expert_gaussian = arch_util.ResidualBlock_noBN(nf=nf)

        if self.mode == 'mixed':
            # 专家 B (Poisson/Detail): 带有 SFT 的残差块，处理信号依赖噪声
            self.expert_poisson_conv1 = nn.Conv2d(nf, nf, 3, 1, 1)
            self.sft = SFT_Layer(nf=nf, para_dim=2)
            self.expert_poisson_conv2 = nn.Conv2d(nf, nf, 3, 1, 1)
            self.relu = nn.ReLU(inplace=True)

            # 门控网络：决定两个专家的权重
            self.gating_net = nn.Sequential(
                nn.Linear(2, 64),
                nn.ReLU(),
                nn.Linear(64, 2),
                nn.Softmax(dim=1)
            )

    def forward(self, x, params):
        # 如果是 Bottleneck 模式，只运行高斯专家 (节省计算 + 符合物理)
        if self.mode == 'gaussian_only':
            return self.expert_gaussian(x)

        # Mixed 模式：运行两个专家并融合
        # 1. 计算权重
        weights = self.gating_net(params)
        w_g = weights[:, 0].view(-1, 1, 1, 1)
        w_p = weights[:, 1].view(-1, 1, 1, 1)

        # 2. 专家 A
        out_g = self.expert_gaussian(x)

        # 3. 专家 B (Poisson)
        res = self.expert_poisson_conv1(x)
        res = self.relu(res)
        res = self.sft(res, params)  # SFT 调制
        res = self.expert_poisson_conv2(res)
        out_p = x + res  # 残差连接

        # 4. 融合
        return w_g * out_g + w_p * out_p


# ==========================================================
# 3. 噪声预测器 (保持不变)
# ==========================================================
class IndependentNoisePredictor(nn.Module):
    def __init__(self, in_channels=3, param_dim=2):
        super(IndependentNoisePredictor, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.LeakyReLU(0.1),
            nn.AdaptiveAvgPool2d(1)
        )
        self.mlp = nn.Sequential(
            nn.Linear(128, 64),
            nn.LeakyReLU(0.1),
            nn.Linear(64, param_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        feat = self.features(x)
        feat = feat.view(feat.size(0), -1)
        params = self.mlp(feat)
        return params


# ==========================================================
# 4. 主网络 FourLLIE_DAMoE (多尺度注入版)
# ==========================================================
class FourLLIE_DAMoE(nn.Module):
    def __init__(self, nf=64):
        super(FourLLIE_DAMoE, self).__init__()

        # --- 原有部分 ---
        self.AmpNet = nn.Sequential(
            AmplitudeNet_skip(8),
            nn.Sigmoid()
        )
        self.nf = nf
        ResidualBlock_noBN_f = functools.partial(arch_util.ResidualBlock_noBN, nf=nf)

        # self.conv_first_1 = nn.Conv2d(3 * 2, nf, 3, 1, 1, bias=True)
        # self.conv_first_2 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)
        # self.conv_first_3 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)

        # --- 修改为：引入 EnhancedResBlock ---
        self.conv_first_1 = nn.Conv2d(3 * 2, nf, 3, 1, 1, bias=True)
        self.enc_res1 = make_layer(EnhancedResBlock, 2, nf=nf)  # 尺度1：2个强化的残差块

        self.conv_first_2 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)
        self.enc_res2 = make_layer(EnhancedResBlock, 2, nf=nf)  # 尺度2：2个强化的残差块

        self.conv_first_3 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)
        self.enc_res3 = make_layer(EnhancedResBlock, 2, nf=nf)  # 尺度3：2个强化的残差块

        # --- 预测器 ---
        self.noise_predictor = IndependentNoisePredictor(in_channels=3)

        # 颜色补偿获取
        # self.color_comprehension = MinimalColorLossTransfer()
        self.color_comprehension = ColorExtractor(nf=nf)

        # --- 特征处理层 ---
        # 1. Bottleneck 层: 最底层，只用高斯专家 (符合你的设想)
        self.moe_bottleneck = MoE_Block(nf=nf, mode='gaussian_only')

        # 2. 变换器部分 (保持不变)
        self.transformer = SFNet(nf)
        self.recon_trunk_light = arch_util.make_layer(ResidualBlock_noBN_f, 6)

        # --- 解码器部分 (Up-sampling) ---

        # Stage 1: L1_fea_3 -> Upsample -> Concat(L1_fea_2)
        self.upconv1 = nn.Conv2d(nf, nf * 4, 3, 1, 1, bias=True)  # 输入改成 nf，稍后解释
        self.pixel_shuffle = nn.PixelShuffle(2)
        # 融合卷积: 将 upsampled 特征和 skip 特征融合
        self.fusion_conv1 = nn.Conv2d(nf * 2, nf, 3, 1, 1)
        self.dec_res1 = make_layer(EnhancedResBlock, 1, nf=nf)

        # MoE Stage 1: 中间层，混合模式
        self.moe_dec1 = MoE_Block(nf=nf, mode='mixed')
        # self.color_fusion1 = PhysicalDepthFusionBlock(in_channels=nf)
        self.color_fusion1 = AdvancedDepthPhysicalFusion(in_channels=nf)

        # Stage 2: Feature -> Upsample -> Concat(L1_fea_1)
        self.upconv2 = nn.Conv2d(nf, nf * 4, 3, 1, 1, bias=True)
        # 融合卷积
        self.fusion_conv2 = nn.Conv2d(nf * 2, nf, 3, 1, 1)
        self.dec_res2 = make_layer(EnhancedResBlock, 1, nf=nf)
        # MoE Stage 2: 浅层，混合模式 (高分辨率，泊松噪声最显著)
        self.moe_dec2 = MoE_Block(nf=nf, mode='mixed')
        # self.color_fusion2 = PhysicalDepthFusionBlock(in_channels=nf)
        self.color_fusion2 = AdvancedDepthPhysicalFusion(in_channels=nf)

        # 末端重建
        self.HRconv = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1, bias=True)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

        self.RACM = RACM()

        # 辅助主干 (为了 out_noise 的初始计算，这里稍微调整逻辑以适配 MoE)
        self.recon_trunk = arch_util.make_layer(ResidualBlock_noBN_f, 1)

    def get_mask(self, dark):
        # ... (保持原代码不变) ...
        light = kornia.filters.gaussian_blur2d(dark, (5, 5), (1.5, 1.5))
        dark = dark[:, 0:1, :, :] * 0.299 + dark[:, 1:2, :, :] * 0.587 + dark[:, 2:3, :, :] * 0.114
        light = light[:, 0:1, :, :] * 0.299 + light[:, 1:2, :, :] * 0.587 + light[:, 2:3, :, :] * 0.114
        noise = torch.abs(dark - light)
        mask = torch.div(light, noise + 0.0001)
        batch_size = mask.shape[0]
        height = mask.shape[2]
        width = mask.shape[3]
        mask_max = torch.max(mask.view(batch_size, -1), dim=1)[0]
        mask_max = mask_max.view(batch_size, 1, 1, 1)
        mask_max = mask_max.repeat(1, 1, height, width)
        mask = mask * 1.0 / (mask_max + 0.0001)
        mask = torch.clamp(mask, min=0, max=1.0)
        return mask.float()

    def forward(self, x, depth):
        _, _, H, W = x.shape
        # 1. 频域增强 (保持不变)
        image_fft = torch.fft.fft2(x, norm='backward')
        mag_image = torch.abs(image_fft)
        pha_image = torch.angle(image_fft)
        curve_amps = self.AmpNet(x)
        mag_image = mag_image / (curve_amps + 0.00000001)
        real_image_enhanced = mag_image * torch.cos(pha_image)
        imag_image_enhanced = mag_image * torch.sin(pha_image)
        img_amp_enhanced = torch.fft.ifft2(torch.complex(real_image_enhanced, imag_image_enhanced), s=(H, W),
                                           norm='backward').real
        x_center = img_amp_enhanced

        # Padding
        rate = 2 ** 3
        pad_h = (rate - H % rate) % rate
        pad_w = (rate - W % rate) % rate
        if pad_h != 0 or pad_w != 0:
            x_center = F.pad(x_center, (0, pad_w, 0, pad_h), "reflect")
            x = F.pad(x, (0, pad_w, 0, pad_h), "reflect")

        # 2. 预测噪声参数
        pred_noise_params = self.noise_predictor(x)
        # 【关键】截断梯度！用于复原网络的参数不应传回梯度给预测器
        params_detach = pred_noise_params.detach()

        color_add = self.color_comprehension(x)

        # 3. 编码器 (Encoder)
        L1_fea_1 = self.lrelu(self.conv_first_1(torch.cat((x_center, x), dim=1)))
        L1_fea_1 = self.enc_res1(L1_fea_1)  # 【新增】深度特征提取
        L1_fea_2 = self.lrelu(self.conv_first_2(L1_fea_1))
        L1_fea_2 = self.enc_res2(L1_fea_2)  # 【新增】深度特征提取
        L1_fea_3 = self.lrelu(self.conv_first_3(L1_fea_2))
        L1_fea_3 = self.enc_res3(L1_fea_3)  # 【新增】深度特征提取

        # 4. 瓶颈层 (Bottleneck) - 只做高斯去噪
        # 输入: L1_fea_3 (最深层特征)
        fea_bottleneck = self.moe_bottleneck(L1_fea_3, params_detach)

        # Transformer 处理 (保持不变)
        fea_light = self.recon_trunk_light(fea_bottleneck)
        h_feature = fea_bottleneck.shape[2]
        w_feature = fea_bottleneck.shape[3]
        mask = self.get_mask(x_center)
        mask = F.interpolate(mask, size=[h_feature, w_feature], mode='nearest')
        fea_unfold = self.transformer(fea_bottleneck)
        channel = fea_bottleneck.shape[1]
        mask = mask.repeat(1, channel, 1, 1)

        # 融合 Transformer 和 CNN 特征
        fea = fea_unfold * (1 - mask) + fea_light * mask
        out_noise = self.recon_trunk(fea)  # [B, nf, H/4, W/4]

        # 5. 解码器 (Decoder) - 逐层 MoE

        # --- Stage 1: 上采样 + 融合 L1_fea_2 ---
        out_noise = self.lrelu(self.pixel_shuffle(self.upconv1(out_noise)))  # [B, nf, H/2, W/2]
        # 拼接 Skip Connection
        out_noise = torch.cat([out_noise, L1_fea_2], dim=1)  # [B, 2*nf, H/2, W/2]
        # 融合通道
        out_noise = self.lrelu(self.fusion_conv1(out_noise))  # [B, nf, H/2, W/2]
        out_noise = self.dec_res1(out_noise)  # 【新增】拼接后的特征消化对齐
        # 【插入 MoE】: 在这里对融合后的特征进行去噪 (Mixed Mode)
        out_noise = self.color_fusion1(out_noise,color_add.detach(),depth)
        out_noise = self.moe_dec1(out_noise, params_detach)

        # --- Stage 2: 上采样 + 融合 L1_fea_1 ---
        out_noise = self.lrelu(self.pixel_shuffle(self.upconv2(out_noise)))  # [B, nf, H, W]
        out_noise = torch.cat([out_noise, L1_fea_1], dim=1)  # [B, 2*nf, H, W]
        out_noise = self.lrelu(self.fusion_conv2(out_noise))  # [B, nf, H, W]
        out_noise = self.dec_res2(out_noise)  # 【新增】拼接后的特征消化对齐
        # 【插入 MoE】: 最浅层去噪 (Mixed Mode)
        out_noise = self.color_fusion2(out_noise,color_add.detach(),depth)
        out_noise = self.moe_dec2(out_noise, params_detach)

        # --- Final Output ---
        out_noise = self.lrelu(self.HRconv(out_noise))
        out_noise = self.conv_last(out_noise)
        out_noise = out_noise + x
        out_noise = self.RACM(out_noise)
        out_noise = out_noise[:, :, :H, :W]

        return out_noise, mag_image, x_center, mask, pred_noise_params, color_add
