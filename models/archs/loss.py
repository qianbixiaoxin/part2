import torch
import torch.nn as nn
import kornia
import torch.nn.functional as F

class SSIMLoss(nn.Module):
    def __init__(self, window_size=11):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size

    def forward(self, pred, target):
        # 注意：pred 和 target 的值域必须在 [0, 1] 之间
        # kornia 内部会自动计算类似 1 - SSIM 的损失值
        loss_ssim = kornia.losses.ssim_loss(pred, target, window_size=self.window_size)
        return loss_ssim

class DecoupledFFTLoss(nn.Module):
    def __init__(self):
        super(DecoupledFFTLoss, self).__init__()
        self.criterion = nn.L1Loss()

    def forward(self, pred, target):
        # 1. 计算 2D 傅里叶变换 (显式指定 dim=(-2,-1) 让代码逻辑更严谨)
        # 此时输出形状仍为 [B, 3, H, W] 的复数张量
        pred_fft = torch.fft.fft2(pred, dim=(-2, -1), norm='ortho')
        target_fft = torch.fft.fft2(target, dim=(-2, -1), norm='ortho')

        # 2. 分离振幅 (Amplitude)
        # torch.abs() 作用于复数时，计算的是 sqrt(real^2 + imag^2)，即振幅
        pred_amp = torch.abs(pred_fft)
        target_amp = torch.abs(target_fft)

        # 3. 分离相位 (Phase)
        # torch.angle() 计算的是复数的辐角，即相位
        pred_phase = torch.angle(pred_fft)
        target_phase = torch.angle(target_fft)

        # 4. 分别计算 L1 损失
        loss_amp = self.criterion(pred_amp, target_amp)
        loss_phase = self.criterion(pred_phase, target_phase)

        # 5. 融合 (通常振幅和相位的权重是 1:1，你也可以根据需要微调)
        loss_fft_total = loss_amp + loss_phase

        return loss_fft_total

def radial_weight(H, W, device):
    y, x = torch.meshgrid(
        torch.linspace(-1,1,H),
        torch.linspace(-1,1,W)
    )
    r = torch.sqrt(x**2 + y**2)
    return r.to(device)

class WeightedFFTLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()

    def forward(self, pred, target):
        B, C, H, W = pred.shape

        pred_fft = torch.fft.fft2(pred, dim=(-2, -1), norm='ortho')
        target_fft = torch.fft.fft2(target, dim=(-2, -1), norm='ortho')

        pred_amp = torch.log(torch.abs(pred_fft) + 1e-6)
        target_amp = torch.log(torch.abs(target_fft) + 1e-6)

        weight = radial_weight(H, W, pred.device)  # 高频权重大

        return torch.mean(torch.abs(pred_amp - target_amp) * weight)


class GradientLoss(nn.Module):
    def __init__(self):
        super(GradientLoss, self).__init__()
        # 定义固定的 Sobel 边缘提取算子
        kernel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
        kernel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3)
        self.register_buffer('weight_x', kernel_x)
        self.register_buffer('weight_y', kernel_y)
        self.l1 = nn.L1Loss()

    def forward(self, pred, target):
        # 将算子扩展到 RGB 3 个通道
        weight_x = self.weight_x.repeat(3, 1, 1, 1)
        weight_y = self.weight_y.repeat(3, 1, 1, 1)

        # 计算预测图像的 x 和 y 方向梯度 (groups=3 表示逐通道卷积)
        pred_grad_x = F.conv2d(pred, weight_x, padding=1, groups=3)
        pred_grad_y = F.conv2d(pred, weight_y, padding=1, groups=3)

        # 计算真实图像的 x 和 y 方向梯度
        target_grad_x = F.conv2d(target, weight_x, padding=1, groups=3)
        target_grad_y = F.conv2d(target, weight_y, padding=1, groups=3)

        # 梯度 L1 误差相加
        loss = self.l1(pred_grad_x, target_grad_x) + self.l1(pred_grad_y, target_grad_y)
        return loss