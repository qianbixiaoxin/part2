import torch
import torch.nn as nn
import torch.fft


class MinimalColorLossTransfer(nn.Module):
    def __init__(self, max_iters=5, eps=1e-8, concat_input=False):
        """
        融合亮度矫正、色彩补偿与频域振幅增强的图像处理模块。
        """
        super(MinimalColorLossTransfer, self).__init__()
        self.max_iters = max_iters
        self.eps = eps
        self.concat_input = concat_input

        # 1. 可学习的亮度矫正参数 (Gamma)
        # 初始化为 0.5 (小于1可提亮图像，适合低照度场景)
        self.gamma = nn.Parameter(torch.tensor([0.5]))

        # 2. 可学习的傅里叶振幅增强系数
        # 初始化为 1.2，增强高频/低频能量
        self.amp_scale = nn.Parameter(torch.tensor([1.2]))

        # 3. 空间域(色彩矫正)与频域(振幅增强)的融合权重
        # 初始各占 50%
        self.alpha = nn.Parameter(torch.tensor([0.5]))

    def forward(self, x):
        """
        输入: x - Tensor, shape (B, 3, H, W)，值域在 [0, 1] 之间
        """
        B, C, H, W = x.shape
        assert C == 3, "输入图片的通道数必须为 3 (RGB)"

        # ==========================================
        # 1. 亮度矫正 (空间域: Differentiable Gamma)
        # ==========================================
        # 限制下限以防止底数为0时求导出现 NaN
        x_clamp = torch.clamp(x, min=self.eps, max=1.0)
        x_bright = torch.pow(x_clamp, self.gamma)

        # ==========================================
        # 2. 色彩补偿 (沿用最小颜色损失算法)
        # ==========================================
        # 对提亮后的图像进行颜色补偿，防止提亮后出现色彩偏移
        means = x_bright.mean(dim=(2, 3), keepdim=True)
        max_mean, max_idx = means.max(dim=1, keepdim=True)
        I_l = torch.gather(x_bright, 1, max_idx.expand(-1, -1, H, W))

        I_comp = x_bright.clone()
        for _ in range(self.max_iters):
            current_means = I_comp.mean(dim=(2, 3), keepdim=True)
            I_comp = I_comp + (max_mean - current_means) * I_l

        mins = I_comp.amin(dim=(2, 3), keepdim=True)
        maxs = I_comp.amax(dim=(2, 3), keepdim=True)

        # 空间域颜色转移特征 I_CT
        I_CT = (I_comp - mins) / (maxs - mins + self.eps)

        # ==========================================
        # 3. 频域增强 (快速傅里叶变换)
        # ==========================================
        # 对提亮后的图像执行二维实数 FFT (rfft2 比 fft2 更适合实数RGB图像，节省显存且避免伪影)
        fft_x = torch.fft.rfft2(x_bright, norm='ortho')

        # 提取振幅和相位
        amp = torch.abs(fft_x)
        phase = torch.angle(fft_x)

        # 增强振幅 (在这里你也可以扩展为使用一个与 amp 尺寸相同的可学习 Mask，进行高/低频解耦增强)
        amp_enhanced = amp * self.amp_scale

        # 结合原相位重建复数张量
        fft_enhanced = amp_enhanced * torch.exp(1j * phase)

        # 逆傅里叶变换还原到空间域
        x_fft = torch.fft.irfft2(fft_enhanced, s=(H, W), norm='ortho')
        x_fft = torch.clamp(x_fft, min=0.0, max=1.0)

        # ==========================================
        # 4. 特征合并与输出
        # ==========================================
        # 使用可学习参数自适应融合色彩矫正特征与频域增强特征
        out_merged = self.alpha * I_CT + (1 - self.alpha) * x_fft

        # 最终动态范围拉伸，确保输出严格在 [0, 1] 之间，防止传入下一层卷积时梯度爆炸
        out_mins = out_merged.amin(dim=(2, 3), keepdim=True)
        out_maxs = out_merged.amax(dim=(2, 3), keepdim=True)
        out_final = (out_merged - out_mins) / (out_maxs - out_mins + self.eps)

        if self.concat_input:
            # 拼接: 原始输入 x + 增强后的输出
            return torch.cat([x, out_final], dim=1)
        else:
            return out_final