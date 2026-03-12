# file: utils/physical_augmentation.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import kornia
import math
from typing import Dict, Tuple, Optional


# ==============================================================================
# 1. 逆 ISP (Inverse ISP Pipeline)
# ==============================================================================
# 原理与动机: 将设备相关的、经过非线性处理的 sRGB 图像，还原为与相机传感器
# 读数线性相关的、物理意义明确的 RAW 数据。这是进行物理真实退化的基础。

def inverse_tonemap(srgb_image: torch.Tensor, curve_type: str = 'gamma_2.2') -> torch.Tensor:
    """
    逆色调映射/逆伽马校正。
    参考文献:
    - [1] Brooks et al., "Unprocessing Images for Learned Raw Denoising", CVPR 2019. (提出通用逆ISP流程)
    - [2] Zamir et al., "Enhancing Low-Light Images...", AAAI 2025. (文中公式(2)的第一步)
    参数选择:
    - 'gamma_2.2' 是最常用且被广泛接受的sRGB标准近似。
    - 更精确的模型会使用可学习的或查找表(LUT)形式的逆色调曲线。
    """
    if curve_type == 'gamma_2.2':
        return torch.pow(srgb_image.clamp(0.0, 1.0), 2.2)
    else:
        # 在此可扩展其他逆色调曲线
        raise NotImplementedError(f"Curve type {curve_type} not implemented.")


def inverse_color_correction(linear_rgb: torch.Tensor, inv_ccm: torch.Tensor) -> torch.Tensor:
    """
    逆色彩校正矩阵。
    参考文献:
    - [1] Zamir et al., "Physics-based Noise Modeling...", PAMI 2021. (Sec 3.1)
    - [2] Wang et al., "ParamISP: Learned Forward and Inverse ISPs...", CVPR 2024. (该论文的核心就是学习参数化的ISP，包括CCM)
    参数选择:
    - CCM (Color Correction Matrix) 是相机特有的。实践中通常从一个包含多种真实相机
      (如Canon, Nikon, Sony)CCM的库中随机采样。inv_ccm 是CCM的逆矩阵。
    """
    return torch.einsum('...ij,...jhw->...ihw', inv_ccm, linear_rgb)


def inverse_white_balance(camera_rgb: torch.Tensor, wb_gains: torch.Tensor) -> torch.Tensor:
    """
    逆白平衡。
    参考文献:
    - 同上，这是ISP的标准步骤。
    参数选择:
    - wb_gains 是一个 [R_gain, G_gain, B_gain] 向量，通常 G_gain=1.0。
    - 在低光图像中，由于人造光源（如白炽灯、霓虹灯）的影响，色温变化很大。
    - LOL-v1 数据集的分析表明 R gain 在 [1.9, 2.4], B gain 在 [1.5, 1.9] 之间波动。
      为了增加多样性，我们可以适当放宽范围。
    """
    return camera_rgb / wb_gains.view(-1, 3, 1, 1)


def mosaic(raw_rgb: torch.Tensor) -> torch.Tensor:
    """
    模拟传感器前的CFA(Color Filter Array)，生成Bayer图像。
    参考文献:
    - [1] He et al., "Rethinking Noise Synthesis and Modeling...", ICCV 2021. (Sec 3.1)
      该文强调了在Bayer RAW上合成噪声的重要性。
    参数选择:
    - 'RGGB' 是最常见的Bayer模式。
    """
    b, _, h, w = raw_rgb.shape
    mosaic_img = torch.zeros((b, 1, h, w), device=raw_rgb.device)
    # R channel
    mosaic_img[:, 0, 0::2, 0::2] = raw_rgb[:, 0, 0::2, 0::2]
    # G channels
    mosaic_img[:, 0, 0::2, 1::2] = raw_rgb[:, 1, 0::2, 1::2]
    mosaic_img[:, 0, 1::2, 0::2] = raw_rgb[:, 1, 1::2, 0::2]
    # B channel
    mosaic_img[:, 0, 1::2, 1::2] = raw_rgb[:, 2, 1::2, 1::2]
    return mosaic_img


# ==============================================================================
# 2. RAW 域退化 (RAW Domain Degradation)
# ==============================================================================
# 原理与动机: 在这个线性、物理意义明确的空间中，我们可以最精确地模拟
# 光子数量减少（曝光）和传感器噪声（泊松-高斯）。

def apply_exposure(bayer_raw: torch.Tensor, gain: float) -> torch.Tensor:
    """
    降低曝光。
    参考文献:
    - [1] Zamir et al., "Enhancing Low-Light Images...", AAAI 2025. (公式2)
    参数选择:
    - gain = 2^(-g)，其中g是曝光补偿档位(stops)。
    - LOL数据集通常是降低2-4档。我们可以设 g 在 [1.5, 4.0] 范围内。
      gain 对应的范围约为 [0.0625, 0.35]。
    """
    return bayer_raw * gain


def apply_shot_read_noise(image: torch.Tensor, shot_noise_k: torch.Tensor, read_noise_s: torch.Tensor) -> torch.Tensor:
    """
    向图像批次添加泊松-高斯噪声。

    Args:
        image (Tensor): 输入图像批次 (B, C, H, W)。
        shot_noise_k (Tensor): 散粒噪声强度参数，shape (B,)。
        read_noise_s (Tensor): 读出噪声强度参数，shape (B,)。

    Returns:
        Tensor: 添加噪声后的图像批次。
    """
    # 【核心修正】将 1D 参数张量 reshape 为 4D 以便广播
    # (B,) -> (B, 1, 1, 1)
    shot_k_reshaped = shot_noise_k.view(-1, 1, 1, 1)
    read_s_reshaped = read_noise_s.view(-1, 1, 1, 1)

    # 计算噪声方差图。现在广播可以正确工作了。
    variance = shot_k_reshaped * image.clamp(min=0) + read_s_reshaped ** 2

    # 从方差生成高斯噪声
    # torch.randn_like(image) 生成与 image 形状相同的标准正态分布噪声
    noise = torch.randn_like(image) * torch.sqrt(variance)

    return image + noise

def apply_motion_blur(image_batch: torch.Tensor, sigma: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """
    对一个图像批次应用运动模糊，每个图像有其自己的 sigma 和 angle。

    Args:
        image_batch (Tensor): 输入的图像批次 (B, C, H, W)。
        sigma (Tensor): 模糊程度张量，shape (B,)。
        angle (Tensor): 模糊角度张量，shape (B,)。

    Returns:
        Tensor: 模糊后的图像批次。
    """
    output_batch = image_batch.clone()
    batch_size = image_batch.shape[0]

    # 找出需要进行模糊操作的样本
    # (即 sigma 值大于一个很小的阈值，避免对 sigma=0 的样本进行不必要计算)
    indices_to_blur = torch.where(sigma > 1e-6)[0]

    # 如果没有任何样本需要模糊，直接返回
    if len(indices_to_blur) == 0:
        return output_batch

    # 对需要模糊的样本进行分组，相同参数的可以一起处理以提高效率
    # (简单起见，这里我们逐个处理，对于小批次这足够高效)
    # 更优化的方法是分组处理具有相似 (sigma, angle) 的样本
    for i in indices_to_blur:
        # 取出单个样本和其对应的参数
        single_image = image_batch[i:i + 1]  # 保持批次维度 (1, C, H, W)
        single_sigma = sigma[i]
        single_angle = angle[i]

        # 生成模糊核
        kernel_size = int(single_sigma * 5)
        if kernel_size % 2 == 0:
            kernel_size += 1

        kernel = get_motion_blur_kernel(kernel_size, single_sigma.item(), single_angle.item())
        kernel = kernel.to(image_batch.device)

        # 应用卷积
        # 卷积核需要 shape (out_channels, in_channels, kH, kW)
        num_channels = single_image.shape[1]
        # 对每个通道使用相同的模糊核
        kernel_reshaped = kernel.view(1, 1, kernel_size, kernel_size).repeat(num_channels, 1, 1, 1)

        # padding='same' 需要 PyTorch 1.9+，更通用的方式是手动计算 padding
        padding = kernel_size // 2

        blurred_image = F.conv2d(single_image, kernel_reshaped, padding=padding, groups=num_channels)

        # 将模糊后的结果放回输出批次
        output_batch[i] = blurred_image

    return output_batch


def get_motion_blur_kernel(kernel_size: int, sigma: float, angle: float) -> torch.Tensor:
    """生成一个运动模糊核"""
    kernel = torch.zeros((kernel_size, kernel_size))
    center = kernel_size // 2

    # 角度转弧度
    angle_rad = -math.radians(angle)

    # Bresenham's line algorithm like drawing
    x_center, y_center = float(center), float(center)
    dx = math.cos(angle_rad)
    dy = math.sin(angle_rad)

    length = int(sigma * 2.5)  # 控制线的长度

    line_points = []
    for i in range(-length, length + 1):
        x = int(round(x_center + i * dx))
        y = int(round(y_center + i * dy))
        if 0 <= x < kernel_size and 0 <= y < kernel_size:
            line_points.append((x, y))

    if not line_points:
        kernel[center, center] = 1.0
        return kernel

    # 去重并赋值
    unique_points = list(set(line_points))
    for x, y in unique_points:
        kernel[y, x] = 1.0

    # 归一化
    kernel /= kernel.sum()
    return kernel


# ==============================================================================
# 3. 前向 ISP (Forward ISP Pipeline)
# ==============================================================================
# 原理与动机: 将处理过的RAW数据重新转换回标准的sRGB图像，以匹配模型的
# 输入和最终的显示需求。这必须与逆ISP过程严格对应。

def demosaic_bilinear(bayer_img: torch.Tensor) -> torch.Tensor:
    """
    简易双线性去马赛克。
    参考文献:
    - [1] "Camera Image Processing Pipeline", a tutorial by Jack T.
    参数选择:
    - 双线性是最简单、计算最快的方法。更复杂的方法(如Malvar-He-Cutler)可以提供更好的结果，
      但会增加复杂性。对于数据增强，双线性通常足够。
    """
    b, _, h, w = bayer_img.shape
    # 重新排列以形成 2x2 的 RGGB 块
    red = bayer_img[:, :, 0::2, 0::2]
    green_red = bayer_img[:, :, 0::2, 1::2]
    green_blue = bayer_img[:, :, 1::2, 0::2]
    blue = bayer_img[:, :, 1::2, 1::2]

    # 使用插值来填充缺失的颜色通道
    f_r = F.interpolate(red, scale_factor=2, mode='bilinear', align_corners=False)
    f_g = F.interpolate((green_red + green_blue) / 2.0, scale_factor=2, mode='bilinear', align_corners=False)
    f_b = F.interpolate(blue, scale_factor=2, mode='bilinear', align_corners=False)

    return torch.cat([f_r, f_g, f_b], dim=1)


# ==============================================================================
# 4. 主类 (Main Augmentation Class)
# ==============================================================================


class PhysicalAugmentation(nn.Module):
    def __init__(self, opt: Dict):
        super().__init__()
        # 【修改】从 opt 中获取物理增强的特定配置
        self.cfg = opt.get('physical_aug', {})
        self.mix_prob = self.cfg.get('mix_prob', 0.5)

        # 加载CCM矩阵库
        ccm_path = self.cfg.get('ccm_bank_path', '/home/zts/013_CVPR26/FourLLIE_v1/assets/ccm_bank.npy')
        ccm_bank = torch.from_numpy(np.load(ccm_path)).float()
        with torch.no_grad():
            inv_ccm_bank = torch.inverse(ccm_bank)

        self.register_buffer('ccm_bank', ccm_bank)
        self.register_buffer('inv_ccm_bank', inv_ccm_bank)

    # =========================================================================
    #  【核心修改】1. 实现新的 forward 方法，用于创建混合批次
    # =========================================================================
    def forward(self, gt_srgb: torch.Tensor) -> Tuple[torch.Tensor, Dict, torch.Tensor]:
        """
        对一个批次的图像进行物理退化。
        一部分批次应用增强，另一部分保持原样。

        Args:
            gt_srgb (Tensor): 输入的高质量sRGB图像批次, shape (B, 3, H, W)。

        Returns:
            - degraded_batch: 混合后的低质图像批次。
            - params_batch: 包含所有退化参数的字典，包括一个'is_augmented'标记。
            - nlm_batch: 噪声水平图批次。
        """
        device = gt_srgb.device
        batch_size = gt_srgb.shape[0]

        if batch_size < 2 or self.mix_prob >= 1.0:
            return self.apply_full_degradation(gt_srgb)

        if self.mix_prob <= 0.0:
            degraded_original = gt_srgb.clone()
            params_original = self.get_identity_params(batch_size, device)
            params_original['is_augmented'] = torch.zeros(batch_size, 1, device=device)
            h, w = gt_srgb.shape[2:]
            nlm_original = torch.zeros(batch_size, 1, h, w, device=device)
            return degraded_original, params_original, nlm_original

        split_idx = int(batch_size * self.mix_prob)
        if split_idx == 0: split_idx = 1
        if split_idx == batch_size and batch_size > 1: split_idx = batch_size - 1

        gt_augmented_part = gt_srgb[:split_idx]
        gt_original_part = gt_srgb[split_idx:]
        num_augmented = split_idx
        num_original = batch_size - split_idx

        # 分别处理
        degraded_augmented, params_augmented, nlm_augmented = self.apply_full_degradation(gt_augmented_part)
        degraded_original = gt_original_part.clone()
        params_original = self.get_identity_params(num_original, device)
        h, w = gt_original_part.shape[2:]
        nlm_original = torch.zeros(num_original, 1, h, w, device=device)

        # 合并结果
        degraded_batch = torch.cat([degraded_augmented, degraded_original], dim=0)
        nlm_batch = torch.cat([nlm_augmented, nlm_original], dim=0)

        # 合并参数字典
        params_batch = {}
        params_augmented['is_augmented'] = torch.ones(num_augmented, 1, device=device)
        params_original['is_augmented'] = torch.zeros(num_original, 1, device=device)

        # 统一键，以增强字典为准
        all_keys = params_augmented.keys()
        for key in all_keys:
            val_aug = params_augmented.get(key)
            val_orig = params_original.get(key)

            if val_aug is None or val_orig is None: continue

            if val_aug.dim() > val_orig.dim():
                val_orig = val_orig.view(val_orig.shape[0], *([1] * (val_aug.dim() - val_orig.dim())))
                val_orig = val_orig.expand(num_original, *val_aug.shape[1:])

            params_batch[key] = torch.cat([val_aug, val_orig], dim=0)

        return degraded_batch, params_batch, nlm_batch

    # =========================================================================
    #  【核心修改】2. 重构原始 forward 为 apply_full_degradation
    # =========================================================================
    def apply_full_degradation(self, gt_srgb: torch.Tensor, attack_config: Optional[Dict] = None) -> Tuple[
        torch.Tensor, Dict, torch.Tensor]:
        """
        主函数，对整个批次执行物理退化流程。
        """
        device = gt_srgb.device
        batch_size = gt_srgb.shape[0]
        params = self.get_random_params_batch(batch_size, device)

        # ----------------- 逆 ISP (批次操作) -----------------
        linear_rgb = inverse_tonemap(gt_srgb)
        inv_ccm = self.inv_ccm_bank[params['ccm_id']].to(device)
        camera_rgb = inverse_color_correction(linear_rgb, inv_ccm)

        wb_gains_inv = torch.stack([
            1.0 / params['wb_r_gain'],
            torch.ones_like(params['wb_r_gain']),
            1.0 / params['wb_b_gain']
        ], dim=1)
        raw_rgb = inverse_white_balance(camera_rgb, wb_gains_inv.view(batch_size, 3, 1, 1))
        bayer_gt = mosaic(raw_rgb.clamp(0.0, 1.0))

        # ----------------- RAW 域退化 (批次操作) -----------------
        degraded_bayer = bayer_gt.clone()

        # --- 曝光 ---
        if attack_config is None or attack_config.get('apply_exposure', True):
            gain = 2.0 ** (-params['g'])
            degraded_bayer = apply_exposure(degraded_bayer, gain.view(batch_size, 1, 1, 1))
            params['gain'] = gain  # 【重命名】以匹配损失函数中的 param_order

        # --- 模糊 ---
        if params['blur_sigma'] is not None:
            if attack_config is None or attack_config.get('apply_blur', True):
                degraded_bayer = apply_motion_blur(degraded_bayer, params['blur_sigma'], params['blur_angle'])

        # --- 噪声 ---
        shot_k = params['shot_k'] if (
                    attack_config is None or attack_config.get('apply_shot_noise', True)) else torch.zeros_like(
            params['shot_k'])
        read_s = params['read_s'] if (
                    attack_config is None or attack_config.get('apply_read_noise', True)) else torch.zeros_like(
            params['read_s'])
        degraded_bayer = apply_shot_read_noise(degraded_bayer, shot_k, read_s)
        params['noise_sigma_shot'] = shot_k  # 【重命名】
        params['noise_sigma_read'] = read_s  # 【重命名】

        degraded_bayer = degraded_bayer.clamp(0.0, 1.0)

        # --- 生成退化图 ---
        gt_noise_variance = shot_k.view(batch_size, 1, 1, 1) * degraded_bayer.clamp(min=0) + read_s.view(batch_size, 1,
                                                                                                         1, 1) ** 2
        gt_degradation_map = torch.tanh(gt_noise_variance * 10)

        # ----------------- 前向 ISP (批次操作) -----------------
        demosaiced_rgb = demosaic_bilinear(degraded_bayer)

        wb_gains_fwd = torch.stack([
            params['wb_r_gain'],
            torch.ones_like(params['wb_r_gain']),
            params['wb_b_gain']
        ], dim=1)
        wb_rgb = demosaiced_rgb * wb_gains_fwd.view(batch_size, 3, 1, 1)

        ccm = self.ccm_bank[params['ccm_id']].to(device)
        srgb_linear = inverse_color_correction(wb_rgb, torch.inverse(ccm))
        degraded_srgb = inverse_tonemap(srgb_linear.clamp(0.0, 1.0), 'gamma_2.2')

        # 【新增】为 gamma 添加一个值，即使它是固定的，以匹配损失函数
        params['gamma'] = torch.full((batch_size,), 2.2, device=device)

        return degraded_srgb, params, gt_degradation_map

    def get_random_params_batch(self, batch_size: int, device) -> Dict:
        """从配置范围中为整个批次采样一组随机参数"""
        params = {}
        # 对每个参数都采样 batch_size 次
        params['g'] = torch.rand(batch_size, device=device) * (self.cfg['g_range'][1] - self.cfg['g_range'][0]) + \
                      self.cfg['g_range'][0]
        params['shot_k'] = torch.rand(batch_size, device=device) * (
                    self.cfg['shot_k_range'][1] - self.cfg['shot_k_range'][0]) + self.cfg['shot_k_range'][0]
        params['read_s'] = torch.rand(batch_size, device=device) * (
                    self.cfg['read_s_range'][1] - self.cfg['read_s_range'][0]) + self.cfg['read_s_range'][0]
        params['wb_r_gain'] = torch.rand(batch_size, device=device) * (
                    self.cfg['wb_r_range'][1] - self.cfg['wb_r_range'][0]) + self.cfg['wb_r_range'][0]
        params['wb_b_gain'] = torch.rand(batch_size, device=device) * (
                    self.cfg['wb_b_range'][1] - self.cfg['wb_b_range'][0]) + self.cfg['wb_b_range'][0]
        params['ccm_id'] = torch.randint(0, self.ccm_bank.shape[0], (batch_size,), device=device)

        if 'blur_sigma_range' in self.cfg:
            params['blur_sigma'] = torch.rand(batch_size, device=device) * (
                        self.cfg['blur_sigma_range'][1] - self.cfg['blur_sigma_range'][0]) + \
                                   self.cfg['blur_sigma_range'][0]
            params['blur_angle'] = torch.rand(batch_size, device=device) * (
                        self.cfg['blur_angle_range'][1] - self.cfg['blur_angle_range'][0]) + \
                                   self.cfg['blur_angle_range'][0]
        else:
            params['blur_sigma'] = None
            params['blur_angle'] = None
        return params

    def get_identity_params(self, batch_size: int, device) -> Dict:
        """为未增强的图像生成单位/零参数"""
        params = {}
        # 曝光
        params['gain'] = torch.ones(batch_size, device=device)
        params['gamma'] = torch.ones(batch_size, device=device)  # gamma=1 表示线性
        # 模糊
        params['blur_sigma'] = torch.zeros(batch_size, device=device)
        params['blur_angle'] = torch.zeros(batch_size, device=device)
        # 噪声
        params['noise_sigma_shot'] = torch.zeros(batch_size, device=device)
        params['noise_sigma_read'] = torch.zeros(batch_size, device=device)
        # CCM
        params['ccm_id'] = torch.zeros(batch_size, dtype=torch.long, device=device)  # 假设 id=0 是单位矩阵或一个标准矩阵
        return params
