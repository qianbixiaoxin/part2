# In file: models/archs/CM_FourLLIE.py

import torch
import torch.nn as nn
import functools
import kornia.filters
import torch.nn.functional as F
from .SFBlock import SFNet, AmplitudeNet_skip
from . import arch_util as arch_util
from .causal_expert import CausalExpert  # <--- 引入我们刚刚创建的模块


class CMFourLLIE(nn.Module):
    def __init__(self, nf=64, causal_expert_nf=64, num_experts=3):
        super(CMFourLLIE, self).__init__()

        # --- FourLLIE 原始结构 ---
        self.AmpNet = nn.Sequential(AmplitudeNet_skip(8), nn.Sigmoid())
        self.nf = nf
        ResidualBlock_noBN_f = functools.partial(arch_util.ResidualBlock_noBN, nf=nf)
        self.conv_first_1 = nn.Conv2d(3 * 2, nf, 3, 1, 1, bias=True)
        self.conv_first_2 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)
        self.conv_first_3 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)
        self.feature_extraction = arch_util.make_layer(ResidualBlock_noBN_f, 1)
        self.recon_trunk = arch_util.make_layer(ResidualBlock_noBN_f, 1)
        self.upconv1 = nn.Conv2d(nf * 2, nf * 4, 3, 1, 1, bias=True)
        self.upconv2 = nn.Conv2d(nf * 2, nf * 4, 3, 1, 1, bias=True)
        self.pixel_shuffle = nn.PixelShuffle(2)
        self.HRconv = nn.Conv2d(nf * 2, nf, 3, 1, 1, bias=True)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1, bias=True)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.transformer = SFNet(nf)
        self.recon_trunk_light = arch_util.make_layer(ResidualBlock_noBN_f, 6)

        # --- 即插即用的 CausalExpert 模块 ---
        self.causal_expert = CausalExpert(nf=nf, num_experts=num_experts)

        # 缓存最后一次的输出
        self.last_outputs = {}

    def get_mask(self, dark):
        light = kornia.filters.gaussian_blur2d(dark, (5, 5), (1.5, 1.5))
        dark = dark[:, 0:1, :, :] * 0.299 + dark[:, 1:2, :, :] * 0.587 + dark[:, 2:3, :, :] * 0.114
        light = light[:, 0:1, :, :] * 0.299 + light[:, 1:2, :, :] * 0.587 + light[:, 2:3, :, :] * 0.114
        noise = torch.abs(dark - light)
        mask = torch.div(light, noise + 1e-4)

        B, _, H, W = mask.shape
        mask_max = torch.max(mask.view(B, -1), dim=1)[0].view(B, 1, 1, 1)
        mask = mask * 1.0 / (mask_max + 1e-4)
        mask = torch.clamp(mask, min=0, max=1.0)
        return mask.float()

    def forward(self, x):
        # --- FourLLIE 前半部分：特征提取 ---
        _, _, H, W = x.shape
        image_fft = torch.fft.fft2(x, norm='backward')
        mag_image = torch.abs(image_fft)
        pha_image = torch.angle(image_fft)
        curve_amps = self.AmpNet(x)
        mag_image_out = mag_image / (curve_amps + 1e-8)
        real = mag_image_out * torch.cos(pha_image)
        imag = mag_image_out * torch.sin(pha_image)
        img_amp_enhanced = torch.fft.ifft2(torch.complex(real, imag), s=(H, W), norm='backward').real
        x_center = img_amp_enhanced

        rate, pad_h, pad_w = 8, (8 - H % 8) % 8, (8 - W % 8) % 8
        if pad_h != 0 or pad_w != 0:
            x_padded = F.pad(x, (0, pad_w, 0, pad_h), "reflect")
            x_center_padded = F.pad(x_center, (0, pad_w, 0, pad_h), "reflect")
        else:
            x_padded = x
            x_center_padded = x_center

        L1_fea_1 = self.lrelu(self.conv_first_1(torch.cat((x_center_padded, x_padded), dim=1)))
        L1_fea_2 = self.lrelu(self.conv_first_2(L1_fea_1))
        L1_fea_3 = self.lrelu(self.conv_first_3(L1_fea_2))
        fea = self.feature_extraction(L1_fea_3)

        # --- **插入 CausalExpert 模块进行特征净化** ---
        purified_fea, theta_hat, nlm_hat, expert_weights = self.causal_expert(fea, L1_fea_2,  )

        # --- FourLLIE 后半部分：特征融合与重建 ---
        fea_light = self.recon_trunk_light(purified_fea)
        h_f, w_f = purified_fea.shape[2:]
        mask = self.get_mask(x_center_padded)
        mask = F.interpolate(mask, size=[h_f, w_f], mode='nearest')
        fea_unfold = self.transformer(purified_fea)

        mask = mask.repeat(1, self.nf, 1, 1)
        fea_fused = fea_unfold * (1 - mask) + fea_light * mask

        out = self.recon_trunk(fea_fused)
        out = torch.cat([out, L1_fea_3], dim=1)
        out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))
        out = torch.cat([out, L1_fea_2], dim=1)
        out = self.lrelu(self.pixel_shuffle(self.upconv2(out)))
        out = torch.cat([out, L1_fea_1], dim=1)
        out = self.lrelu(self.HRconv(out))
        out = self.conv_last(out)

        restored = (out + x_padded)[:, :, :H, :W]

        # --- 打包所有输出 ---
        outputs = {
            "restored": restored,
            "mag_image": mag_image_out,  # for original amp loss
            "theta_hat": theta_hat,
            "nlm_hat": nlm_hat,
            "expert_weights": expert_weights
        }
        self.last_outputs = outputs
        return outputs

    # 添加 get_last_outputs 方法
    def get_last_outputs(self):
        return self.last_outputs
