import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

"""
Physical Degradation Synthesis (PGDS) Module
-------------------------------------------
This module implements a fully differentiable pipeline to simulate the physical
generation of noisy low-light images. It supports gradient propagation from 
the output image back to the noise parameters, enabling 'Adversarial Attacks' 
in the parameter space.

References:
1. Brooks, T., et al. "Unprocessing Images for Learned Raw Denoising." CVPR 2019.
   (Basis for the Inverse ISP pipeline)
2. Foi, A., et al. "Practical Poissonian-Gaussian noise modeling..." TIP 2008.
   (Basis for the heteroscedastic noise model)
3. Finlayson, G., et al. "Color Correction Matrix computation." 
   (Basis for CCM operations)
"""


class PhysicalAugmentation(nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        self.device = device

        # === 1. 真实相机元数据 (Real Camera Metadata) ===
        # 来自 Brooks et al. CVPR 2019 数据集。
        # 这些矩阵定义了如何从 Camera RGB 转换到 sRGB。
        # Inverse 过程我们需要求逆。
        # 格式: [R_row, G_row, B_row]
        self.camera_ccms = torch.tensor([
            [[1.0234, -0.2969, -0.2266], [-0.5625, 1.6328, -0.0469], [-0.0703, -0.1223, 1.1926]],  # Canon 5D
            [[0.4913, 0.5064, -0.0023], [-0.0911, 0.8753, 0.2159], [-0.0063, 0.1309, 0.8754]],  # Nikon D700
            [[0.8380, -0.2630, -0.0639], [-0.2887, 1.0725, 0.3249], [-0.0627, 0.1427, 0.5438]],  # Canon EOS 40D
            [[0.730, -0.198, -0.021], [-0.208, 0.994, 0.138], [-0.038, 0.119, 0.697]],  # Sony Alpha 7
        ], device=self.device).float()


    def sample_params(self, B):
        """随机采样物理参数，用于非攻击模式"""
        # 1. 随机选择 CCM 索引
        ccm_indices = torch.randint(0, len(self.camera_ccms), (B,), device=self.device)
        batch_ccms = self.camera_ccms[ccm_indices]

        # 2. 随机生成白平衡增益
        red_gains = torch.empty(B, 1, 1, 1, device=self.device).uniform_(1.9, 2.4)
        blue_gains = torch.empty(B, 1, 1, 1, device=self.device).uniform_(1.5, 1.9)
        wb_gains = torch.cat([red_gains, torch.ones_like(red_gains), blue_gains], dim=1)

        # 3. 随机噪声参数
        shot_k = torch.exp(torch.empty(B, device=self.device).uniform_(np.log(0.001), np.log(0.01)))
        read_s = torch.exp(torch.empty(B, device=self.device).uniform_(np.log(0.0001), np.log(0.005)))

        # 【关键修改】调整维度为 (B, 1) 以便后续 cat/stack
        shot_k = shot_k.view(B, 1)
        read_s = read_s.view(B, 1)

        # 【关键修改】返回字典，匹配 optimize_parameters 中的调用
        return {
            'ccm': batch_ccms,
            'wb_gains': wb_gains,
            'shot_k': shot_k,
            'read_s': read_s
        }

    # =============================================================
    # === Part A: Inverse ISP (sRGB -> Linear RAW) ===
    # =============================================================
    def inverse_isp(self, img, batch_ccms, wb_gains):
        """
        Ref: Brooks et al. "Unprocessing Images for Learned Raw Denoising"
        """
        B, C, H, W = img.shape

        # 1. Inverse Tone Mapping (Gamma Expansion)
        # 将非线性的 sRGB 扩展回线性空间。
        # 为了可微性，使用 Gamma 2.2 近似 (标准 sRGB 曲线带有线性趾部，这里做平滑近似)
        linear_srgb = torch.pow(img.clamp(1e-8, 1.0), 2.2)

        # 2. Inverse CCM (sRGB -> Camera RGB)
        # Linear sRGB 是标准化色彩空间，Camera RGB 是设备相关色彩空间。
        # Formula: I_cam = I_srgb * CCM^(-1)
        batch_inv_ccms = torch.inverse(batch_ccms)  # (B, 3, 3)

        # Reshape for matmul: (B, H*W, 3)
        img_flat = linear_srgb.permute(0, 2, 3, 1).reshape(B, -1, 3)
        cam_rgb_flat = torch.bmm(img_flat, batch_inv_ccms.transpose(1, 2))
        cam_rgb = cam_rgb_flat.reshape(B, H, W, 3).permute(0, 3, 1, 2)

        # 3. Inverse White Balance
        # 移除为了让白色看起来白而施加的增益。
        # Formula: I_raw = I_cam / Gains
        raw_rgb = cam_rgb / (wb_gains + 1e-8)

        return torch.clamp(raw_rgb, 0.0, 1.0)

    # =============================================================
    # === Part B: Mosaic & Noise (The Attack Surface) ===
    # =============================================================
    def mosaic(self, rgb):
        """Extracts RGGB Bayer pattern from RGB image."""
        # 简单的切片操作，完全可微
        B, C, H, W = rgb.shape
        r = rgb[:, 0, 0::2, 0::2]
        g1 = rgb[:, 1, 0::2, 1::2]
        g2 = rgb[:, 1, 1::2, 0::2]
        b = rgb[:, 2, 1::2, 1::2]
        # Stack into 4 channels to simulate packed RAW (H/2, W/2, 4) or keep single channel
        # Here we return a single channel mosaic roughly simulating a sensor
        bayer = torch.zeros(B, 1, H, W, device=rgb.device)
        bayer[:, 0, 0::2, 0::2] = r
        bayer[:, 0, 0::2, 1::2] = g1
        bayer[:, 0, 1::2, 0::2] = g2
        bayer[:, 0, 1::2, 1::2] = b
        return bayer

    def apply_noise(self, bayer, shot_k, read_s):
        """
        Ref: Foi et al. TIP 2008.
        Model: y = x + n, where Var(n) = a*x + b
        """
        B = bayer.shape[0]
        # 将参数 reshape 以匹配广播
        k = shot_k.view(B, 1, 1, 1)
        s = read_s.view(B, 1, 1, 1)

        # 计算每个像素的方差
        # 信号依赖部分 (Poisson) + 信号独立部分 (Gaussian Read Noise)
        variance = k * bayer.clamp(min=0) + s ** 2

        # 采样标准高斯噪声，然后缩放
        # Reparameterization Trick: 保持梯度流向 variance -> k, s
        noise = torch.randn_like(bayer) * torch.sqrt(variance + 1e-10)

        noisy_bayer = bayer + noise
        return noisy_bayer, variance

    # =============================================================
    # === Part C: Forward ISP (Reprocessing) ===
    # =============================================================
    def demosaic(self, bayer):
        """
        Bilinear Demosaicing.
        Uses convolution kernels to be fast and fully differentiable.
        """
        # 定义卷积核来实现双线性插值
        # 这里为了代码简洁，使用 PyTorch 内置的 interpolate
        # (虽然不完全等于专业的 demosaic，但在模拟低光训练数据时足够有效且梯度稳定)
        # 更严谨的做法是针对 RGGB 分别做卷积

        # 简单方案：直接双线性插值 (Input is 1 channel, need to recover 3)
        # 为了更好的效果，我们使用这种 trick:
        # 将 Bayer 拆分为 R, G1, G2, B 四个通道的图 (H/2, W/2)
        r = bayer[:, :, 0::2, 0::2]
        g1 = bayer[:, :, 0::2, 1::2]
        g2 = bayer[:, :, 1::2, 0::2]
        b = bayer[:, :, 1::2, 1::2]

        # Average Green
        g_avg = (g1 + g2) / 2

        # Upsample back to H, W
        scale = 2
        r_up = F.interpolate(r, scale_factor=scale, mode='bilinear', align_corners=False)
        g_up = F.interpolate(g_avg, scale_factor=scale, mode='bilinear', align_corners=False)
        b_up = F.interpolate(b, scale_factor=scale, mode='bilinear', align_corners=False)

        return torch.cat([r_up, g_up, b_up], dim=1)

    def forward_isp(self, raw_rgb, batch_ccms, wb_gains):
        """
        Re-applies ISP steps to go from Noisy RAW -> Noisy sRGB.
        """
        B, C, H, W = raw_rgb.shape

        # 1. Forward White Balance
        wb_rgb = raw_rgb * wb_gains

        # 2. Forward CCM (Camera RGB -> sRGB)
        img_flat = wb_rgb.permute(0, 2, 3, 1).reshape(B, -1, 3)
        # Use transpose of CCM for multiplication
        linear_srgb_flat = torch.bmm(img_flat, batch_ccms.transpose(1, 2))
        linear_srgb = linear_srgb_flat.reshape(B, H, W, 3).permute(0, 3, 1, 2)

        # 3. Tone Mapping (Gamma Compression)
        srgb = torch.pow(linear_srgb.clamp(1e-8, 1.0), 1.0 / 2.2)

        return torch.clamp(srgb, 0, 1)

    def forward(self, gt_img, attack_params=None):
        """
        Args:
            gt_img: Clean sRGB inputs (B, 3, H, W)
            attack_params: Dictionary containing 'shot_k' and 'read_s' (B,) tensors.
                           If None, random sampling is used.
        Returns:
            degraded_img: (B, 3, H, W)
            params_gt: (B, 2) [shot, read]
        """
        B = gt_img.shape[0]

        # 1. 获取物理参数 (如果没被攻击，就随机生成)
        sample_dict = self.sample_params(B)
        batch_ccms, wb_gains, rand_shot, rand_read = sample_dict['ccm'], sample_dict['wb_gains'], sample_dict['shot_k'], sample_dict['read_s']

        if attack_params is not None:
            # === ATTACK INJECTION ===
            # 这里接收来自外部梯度更新后的参数
            shot_k = attack_params['shot_k']
            read_s = attack_params['read_s']
        else:
            shot_k = rand_shot
            read_s = rand_read

        # 2. Unprocessing (sRGB -> Linear RAW)
        clean_raw = self.inverse_isp(gt_img, batch_ccms, wb_gains)
        # 3. Mosaicing (Linear RAW -> Bayer)
        clean_bayer = self.mosaic(clean_raw)
        # 4. Add Physics-based Noise
        noisy_bayer, noise_map = self.apply_noise(clean_bayer, shot_k, read_s)
        # 5. Demosaicing (Noisy Bayer -> Noisy Linear RAW)
        noisy_raw = self.demosaic(noisy_bayer)
        # 6. Reprocessing (Noisy Linear RAW -> Noisy sRGB)
        degraded_img = self.forward_isp(noisy_raw, batch_ccms, wb_gains)
        # 7. 构建 GT 参数 (用于训练 DA-MoE 的预测器)
        params_gt = torch.stack([shot_k, read_s], dim=1)

        return degraded_img, params_gt