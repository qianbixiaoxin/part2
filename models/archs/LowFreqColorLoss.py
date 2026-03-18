import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm # 【新增引入】

# ==========================================
# 轻量级 PatchGAN 判别器
# ==========================================
class SimplePatchGANDiscriminator(nn.Module):
    def __init__(self, in_channels=3, ndf=32):
        super(SimplePatchGANDiscriminator, self).__init__()
        # 3层极其轻量的卷积，加入 spectral_norm 限制判别器的“脾气”
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels, ndf, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, True),

            spectral_norm(nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1)),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, True),

            spectral_norm(nn.Conv2d(ndf * 2, 1, kernel_size=4, stride=1, padding=1))
        )

    def forward(self, x):
        return self.net(x)


# ==========================================
# 融合数学与 GAN 的低频色彩损失模块
# ==========================================
class LowFreqColorLoss(nn.Module):
    def __init__(self, mode='math', blur_kernel=21, w_cos=0.5, w_l1=0.1, w_tv=0.05, w_gan=0.1):
        """
        :param mode: 'math' (余弦+TV+L1) 或 'gan' (PatchGAN 对抗损失)
        :param blur_kernel: GT低通滤波的卷积核大小 (必须是奇数)
        :param w_cos, w_l1, w_tv: mode='math' 时的各项权重
        :param w_gan: mode='gan' 时的对抗损失权重
        """
        super(LowFreqColorLoss, self).__init__()
        assert mode in ['math', 'gan'], "mode must be 'math' or 'gan'"
        self.mode = mode
        self.blur_kernel = blur_kernel
        self.padding = blur_kernel // 2

        # Math 模式参数
        self.w_cos = w_cos
        self.w_l1 = w_l1
        self.w_tv = w_tv

        # GAN 模式参数
        self.w_gan = w_gan

        if self.mode == 'gan':
            self.discriminator = SimplePatchGANDiscriminator()
            self.gan_loss_fn = nn.BCEWithLogitsLoss()

    def tv_loss(self, x):
        batch_size = x.size()[0]
        h_x, w_x = x.size()[2], x.size()[3]
        count_h = x.size()[1] * (h_x - 1) * w_x
        count_w = x.size()[1] * h_x * (w_x - 1)
        h_tv = torch.pow((x[:, :, 1:, :] - x[:, :, :h_x - 1, :]), 2).sum()
        w_tv = torch.pow((x[:, :, :, 1:] - x[:, :, :, :w_x - 1]), 2).sum()
        return 2 * (h_tv / count_h + w_tv / count_w) / batch_size

    def _get_smoothed_gt_color(self, gt_img):
        """提取真实的低频色彩分布"""
        real_color_map = gt_img / (gt_img.sum(dim=1, keepdim=True) + 1e-4)
        smoothed_gt_color = F.avg_pool2d(
            real_color_map, kernel_size=self.blur_kernel, stride=1, padding=self.padding
        )
        return smoothed_gt_color

    def forward(self, pred_color, gt_img):
        """
        计算主网络 (Generator / ColorEncoder) 的 Loss
        """
        smoothed_gt_color = self._get_smoothed_gt_color(gt_img)

        if self.mode == 'math':
            # ---------------- 模式 1：数学显式约束 ----------------
            cos_sim = F.cosine_similarity(pred_color, smoothed_gt_color, dim=1)
            loss_cos = 1.0 - cos_sim.mean()
            loss_l1 = F.l1_loss(pred_color, smoothed_gt_color)
            loss_smoothness = self.tv_loss(pred_color)

            return (self.w_cos * loss_cos) + (self.w_l1 * loss_l1) + (self.w_tv * loss_smoothness)

        elif self.mode == 'gan':
            # ---------------- 模式 2：GAN 隐式分布约束 ----------------
            # 让判别器对 pred_color 进行打分，生成器希望得分全是 1 (True)
            pred_logits = self.discriminator(pred_color)
            target_real = torch.ones_like(pred_logits)

            loss_g_gan = self.gan_loss_fn(pred_logits, target_real)

            # 【修改点 1】: 将 L1 的权重从 0.1 调高到 0.2 或 0.3。
            # 作用：像一根绳子把颜色死死拽住，绝对不允许它变成溢出的纯白或纯青色！
            loss_l1 = F.l1_loss(pred_color, smoothed_gt_color)
            # 针对蓝色发灰的特制 L1 Loss (R和G权重为1，B通道权重放大为1.5)
            # loss_l1_r = F.l1_loss(pred_color[:, 0], smoothed_gt_color[:, 0])
            # loss_l1_g = F.l1_loss(pred_color[:, 1], smoothed_gt_color[:, 1])
            # loss_l1_b = F.l1_loss(pred_color[:, 2], smoothed_gt_color[:, 2])
            # loss_l1 = (loss_l1_r + loss_l1_g + 1.5 * loss_l1_b) / 3.5  # 给蓝色通道更强的惩罚

            # 【修改点 2】: 加入 TV Loss！
            # 作用：只要生成器敢画出绿色网格或条纹，TV Loss 瞬间爆炸，强迫它变成平滑的水彩块！
            loss_smoothness = self.tv_loss(pred_color)

            # 最终组合：GAN 负责提高饱和度，L1 负责大方向防溢出，TV 负责平滑去网格
            return (self.w_gan * loss_g_gan) + (0.2 * loss_l1) + (self.w_tv * loss_smoothness)

    def compute_D_loss(self, pred_color, gt_img):
        """
        计算判别器 (Discriminator) 自己的 Loss。
        只有在 mode='gan' 时才需要调用这个方法！
        """
        if self.mode != 'gan':
            return torch.tensor(0.0).to(pred_color.device)

        smoothed_gt_color = self._get_smoothed_gt_color(gt_img)

        # 1. 真实色彩图的 Loss (判别器希望给 GT 打分为 1)
        real_logits = self.discriminator(smoothed_gt_color)
        target_real = torch.ones_like(real_logits)
        loss_d_real = self.gan_loss_fn(real_logits, target_real)

        # 2. 预测色彩图的 Loss (判别器希望给 pred 打分为 0)
        # 注意：这里必须加上 .detach()，阻断梯度回传给主网络！
        fake_logits = self.discriminator(pred_color.detach())
        target_fake = torch.zeros_like(fake_logits)
        loss_d_fake = self.gan_loss_fn(fake_logits, target_fake)

        # 判别器总 Loss
        loss_d = (loss_d_real + loss_d_fake) * 0.5
        return loss_d