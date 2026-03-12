# In file: utils/physical_augmentation.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Tuple

"""
This module implements a differentiable physical augmentation pipeline based on an 
inverse camera sensor processing model. It transforms a clean sRGB image back to a 
RAW sensor signal, applies various controllable degradations (low-light, noise, blur), 
and then processes it back to a degraded sRGB image.

This pipeline serves two main purposes:
1.  Generates physically-grounded, low-quality training pairs (var_L, real_H) on-the-fly.
2.  Provides precise ground truth for physical parameters (theta_gt) and noise levels (nlm_gt),
    which are essential for training a query network and a noise-aware MoE router.

Reference Literature & Physical Models:
-   Noise Model: Poisson-Gaussian Noise (Foi, TIP'08; EMVA1288 Standard).
-   Color Correction: 3x3 Color Correction Matrix (Finlayson, TIP'01).
-   White Balance: von Kries model.
-   Tone Mapping: sRGB Gamma Correction (IEC 61966-2.1).
"""


# ==================================
# === ISP Primitive Operations ===
# ==================================

def inverse_tonemap(x: torch.Tensor, gamma: float = 2.2) -> torch.Tensor:
    """ sRGB OETF (opto-electronic transfer function) inverse. Converts non-linear sRGB to linear RGB. """
    return torch.pow(x.clamp(0, 1), gamma)


def tonemap(x: torch.Tensor, gamma: float = 2.2) -> torch.Tensor:
    """ sRGB OETF. Converts linear RGB to non-linear sRGB. """
    return torch.pow(x.clamp(0, 1), 1.0 / gamma)


def inverse_white_balance(x: torch.Tensor, wb_gains_inv: torch.Tensor) -> torch.Tensor:
    """ Reverts white balance by applying inverse gains. Shape (B, 3, 1, 1). """
    return x * wb_gains_inv


def white_balance(x: torch.Tensor, wb_gains: torch.Tensor) -> torch.Tensor:
    """ Applies white balance gains. Shape (B, 3, 1, 1). """
    return x * wb_gains


def inverse_color_correction(x: torch.Tensor, inv_ccm: torch.Tensor) -> torch.Tensor:
    """ Applies inverse CCM. inv_ccm shape (B, 3, 3). """
    B, C, H, W = x.shape
    x_reshaped = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
    camera_rgb = torch.bmm(x_reshaped, inv_ccm)
    return camera_rgb.reshape(B, H, W, C).permute(0, 3, 1, 2)


def color_correction(x: torch.Tensor, ccm: torch.Tensor) -> torch.Tensor:
    """ Applies CCM. ccm shape (B, 3, 3). """
    B, C, H, W = x.shape
    x_reshaped = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
    corrected_rgb = torch.bmm(x_reshaped, ccm)
    return corrected_rgb.reshape(B, H, W, C).permute(0, 3, 1, 2)


def mosaic1(x: torch.Tensor) -> torch.Tensor:
    """ Mosaics a full-color RGB image to a single-channel Bayer array (RGGB pattern). """
    B, C, H, W = x.shape
    bayer = torch.zeros((B, 1, H, W), device=x.device, dtype=x.dtype)

    # Red channel
    bayer[:, 0, 0::2, 0::2] = x[:, 0, 0::2, 0::2]
    # Green channel (top-left)
    bayer[:, 0, 0::2, 1::2] = x[:, 1, 0::2, 1::2]
    # Green channel (bottom-right)
    bayer[:, 0, 1::2, 0::2] = x[:, 1, 1::2, 0::2]
    # Blue channel
    bayer[:, 0, 1::2, 1::2] = x[:, 2, 1::2, 1::2]

    return bayer


def demosaic1(x: torch.Tensor) -> torch.Tensor:
    """ Simple bilinear demosaicing for a single-channel Bayer array. """
    # This is a simplified version. For higher quality, more advanced algorithms can be used.
    return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)

# ========================================
# === Degradation Primitive Operations ===
# ========================================

def apply_exposure(image: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    """ Applies exposure gain. gain shape (B,) -> (B, 1, 1, 1). """
    return image * gain.view(-1, 1, 1, 1)


def apply_shot_read_noise(image: torch.Tensor, shot_k: torch.Tensor, read_s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """ Adds Poisson-Gaussian noise. (Foi, TIP'08) """
    shot_k_reshaped = shot_k.view(-1, 1, 1, 1)
    read_s_reshaped = read_s.view(-1, 1, 1, 1)

    # Calculate noise variance per pixel
    variance = shot_k_reshaped * image.clamp(min=0) + read_s_reshaped ** 2

    # Generate Gaussian noise with the calculated variance
    noise = torch.randn_like(image) * torch.sqrt(variance.clamp(min=1e-8))

    return image + noise, variance.clamp(min=1e-8)


# ... [Your existing apply_motion_blur and get_motion_blur_kernel functions] ...
# Assume they are already corrected for batch processing.
def apply_motion_blur(image_batch: torch.Tensor, sigma: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """
    Applies motion blur to a batch of images, each with its own sigma and angle.
    [Code from previous answer]
    """
    # ... Implementation ...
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
    """
    Generates a motion blur kernel.
    [Code from previous answer]
    """
    # ... Implementation ...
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


# ========================================
# === Main Augmentation Module ===
# ========================================

def mosaic(x: torch.Tensor) -> torch.Tensor:
    """Mosaics a full-color RGB image to a single-channel Bayer array (RGGB pattern)."""
    B, C, H, W = x.shape
    bayer = torch.zeros((B, 1, H, W), device=x.device, dtype=x.dtype)
    bayer[:, 0, 0::2, 0::2] = x[:, 0, 0::2, 0::2]  # Red
    bayer[:, 0, 0::2, 1::2] = x[:, 1, 0::2, 1::2]  # Green
    bayer[:, 0, 1::2, 0::2] = x[:, 1, 1::2, 0::2]  # Green
    bayer[:, 0, 1::2, 1::2] = x[:, 2, 1::2, 1::2]  # Blue
    return bayer


def demosaic(bayer: torch.Tensor) -> torch.Tensor:
    """A simple and stable 5x5 demosaicing implementation."""
    # Malvar-He-Cutler Demosaicing
    # This is a more robust linear interpolation method
    F_G = torch.tensor(
        [[0, 0, -1, 0, 0],
         [0, 0, 2, 0, 0],
         [-1, 2, 4, 2, -1],
         [0, 0, 2, 0, 0],
         [0, 0, -1, 0, 0]], dtype=bayer.dtype, device=bayer.device) / 8.0
    F_R_B = torch.tensor(
        [[0, 0, 0.5, 0, 0],
         [0, -1, 0, -1, 0],
         [-1, 4, 5, 4, -1],
         [0, -1, 0, -1, 0],
         [0, 0, 0.5, 0, 0]], dtype=bayer.dtype, device=bayer.device) / 8.0

    F_G = F_G.view(1, 1, 5, 5)
    F_R_B = F_R_B.view(1, 1, 5, 5)

    # Masks for R, G, B locations
    r_mask = torch.zeros_like(bayer);
    r_mask[:, :, 0::2, 0::2] = 1
    g_mask = torch.zeros_like(bayer);
    g_mask[:, :, 0::2, 1::2] = 1;
    g_mask[:, :, 1::2, 0::2] = 1
    b_mask = torch.zeros_like(bayer);
    b_mask[:, :, 1::2, 1::2] = 1

    # Interpolate Green channel
    green = torch.where(g_mask.bool(), bayer, F.conv2d(bayer, F_G, padding='same'))

    # Let's use a simpler interpolation for R and B to avoid complexity
    R_at_G_rb = (F.conv2d(bayer, torch.tensor([[[[0, 0.5, 0], [0, 0, 0], [0, 0.5, 0]]]], dtype=bayer.dtype,
                                              device=bayer.device), padding='same') + \
                 F.conv2d(bayer, torch.tensor([[[[0, 0, 0], [0.5, 0, 0.5], [0, 0, 0]]]], dtype=bayer.dtype,
                                              device=bayer.device), padding='same'))
    R_at_B = F.conv2d(bayer, torch.tensor([[[[0.25, 0, 0.25], [0, 0, 0], [0.25, 0, 0.25]]]], dtype=bayer.dtype,
                                          device=bayer.device), padding='same')

    red = torch.where(r_mask.bool(), bayer, R_at_G_rb + R_at_B)
    blue = torch.where(b_mask.bool(), bayer, R_at_G_rb + R_at_B)

    return torch.cat([red, green, blue], dim=1)


# ===================================================================
# Physical Augmentation 模块
# ===================================================================
class PhysicalAugmentation(nn.Module):
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        # (参数范围保持不变)
        self.param_ranges = {"awb_prob": 0.5, "awb_rg_range": [0.8, 1.2], "awb_bg_range": [0.8, 1.2], "noise_prob": 0.9,
                             "shot_k_range": [0.001, 0.05], "read_s_range": [0.001, 0.02], "blur_prob": 0.5,
                             "blur_sigma_range": [0.5, 3.0], "jpeg_prob": 0.5, "jpeg_q_range": [30, 95]}
        self.num_params = 7

    def forward(self, gt_img):
        B, C, H, W = gt_img.shape
        device = gt_img.device
        theta_gt = torch.zeros(B, self.num_params, device=device)
        aug_mask = torch.rand(B, device=device) < self.opt.get("aug_prob", 0.8)
        lq = gt_img.clone()

        # ... (AWB step is fine, keep it) ...
        apply_awb = torch.rand(B, device=device) < self.param_ranges["awb_prob"]
        awb_mask = apply_awb & aug_mask
        if awb_mask.any():
            r_gain = torch.empty(B, device=device).uniform_(*self.param_ranges["awb_rg_range"])
            b_gain = torch.empty(B, device=device).uniform_(*self.param_ranges["awb_bg_range"])
            gains = torch.stack([r_gain, torch.ones_like(r_gain), b_gain], dim=1).view(B, 3, 1, 1)
            lq = torch.where(awb_mask.view(B, 1, 1, 1), lq * gains, lq)
            theta_gt[awb_mask, 0] = r_gain[awb_mask]
            theta_gt[awb_mask, 1] = b_gain[awb_mask]

        # --- 2. 转换为 Bayer 阵列 (单通道) ---
        bayer_img = mosaic(lq)

        # --- 3. 噪声注入 和 【核心修复】 ---
        noisy_bayer = bayer_img.clone()
        nlm_gt = torch.zeros_like(bayer_img)

        apply_noise = torch.rand(B, device=device) < self.param_ranges["noise_prob"]
        noise_mask = apply_noise & aug_mask
        if noise_mask.any():
            shot_k = torch.empty(B, device=device).uniform_(*self.param_ranges["shot_k_range"])
            read_s = torch.empty(B, device=device).uniform_(*self.param_ranges["read_s_range"])

            noise_std_map = torch.sqrt(
                torch.clamp(bayer_img * shot_k.view(B, 1, 1, 1), min=0) + read_s.view(B, 1, 1, 1) ** 2)
            noise = torch.randn_like(bayer_img) * noise_std_map

            # 【修复点 1】: 在添加噪声后，立刻对 Bayer 阵列进行裁剪！
            current_noisy_bayer = torch.clamp(bayer_img + noise, 0, 1)

            noisy_bayer = torch.where(noise_mask.view(B, 1, 1, 1), current_noisy_bayer, noisy_bayer)
            nlm_gt = torch.where(noise_mask.view(B, 1, 1, 1), noise_std_map, nlm_gt)
            theta_gt[noise_mask, 2] = shot_k[noise_mask]
            theta_gt[noise_mask, 3] = read_s[noise_mask]

        # --- 4. 去马赛克 (Demosaic) ---
        lq_demosaiced = demosaic(noisy_bayer)

        # 【修复点 2】: 在 Demosaic 之后，再次进行裁剪，作为双重保险！
        lq = torch.clamp(lq_demosaiced, 0, 1)

        # (后续其他退化，如 Blur, JPEG, 在这里进行)
        # ...

        # 【修复点 3】: 在 forward 函数的最后，再次确保最终输出在 [0, 1] 范围内
        lq_final = torch.clamp(lq, 0, 1)

        return lq_final, theta_gt, nlm_gt, aug_mask