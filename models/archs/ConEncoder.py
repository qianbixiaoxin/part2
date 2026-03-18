import torch
import torch.nn as nn
import torch.nn.functional as F


# 1. 基础卷积块
class ResidualDenseBlock_5C(nn.Module):
    def __init__(self, nf=64, gc=32, bias=True):
        super(ResidualDenseBlock_5C, self).__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1, bias=bias)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1, bias=bias)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1, bias=bias)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1, bias=bias)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1, bias=bias)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


# 2. RRDB 特征提取块
class RRDB(nn.Module):
    def __init__(self, nf=64, gc=32):
        super(RRDB, self).__init__()
        self.RDB1 = ResidualDenseBlock_5C(nf, gc)
        self.RDB2 = ResidualDenseBlock_5C(nf, gc)
        self.RDB3 = ResidualDenseBlock_5C(nf, gc)

    def forward(self, x):
        out = self.RDB1(x)
        out = self.RDB2(out)
        out = self.RDB3(out)
        return out * 0.2 + x


# 3. 核心色彩提取网络
class ColorExtractor(nn.Module):
    def __init__(self, in_nc=3, nf=64, nb=3):
        """
        in_nc: 输入通道数，普通RGB图像为3
        nf: 基础通道数
        nb: RRDB模块的数量
        """
        super(ColorExtractor, self).__init__()

        # 输入：原图(3) + 色彩图(3) + 噪声图(1) = 7通道
        # 注意：原作者代码里考虑了别的拼图逻辑，这里我们固定为标准的RGB输入(3+3+3=7)
        self.conv_first = nn.Conv2d(9, nf, 3, 1, 1, bias=True)
        self.conv_second = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)

        # 堆叠 nb 个 RRDB 块
        self.RRDB_trunk = nn.Sequential(*[RRDB(nf=nf, gc=32) for _ in range(nb)])
        self.trunk_conv = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)

        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        # 最终输出精细色彩图的层
        self.fine_tune_color_map = nn.Sequential(
            nn.Conv2d(nf, 3, 1, 1),
            nn.Sigmoid()  # 将颜色限制在0-1之间
        )

    def gradient(self, x):
        """计算图像梯度，用于提取噪声分布"""

        def sub_gradient(x):
            left_shift_x, right_shift_x, grad = torch.zeros_like(x), torch.zeros_like(x), torch.zeros_like(x)
            left_shift_x[:, :, 0:-1] = x[:, :, 1:]
            right_shift_x[:, :, 1:] = x[:, :, 0:-1]
            grad = 0.5 * (left_shift_x - right_shift_x)
            return grad

        return sub_gradient(x), sub_gradient(torch.transpose(x, 2, 3)).transpose(2, 3)

    def forward(self, x):
        # 假设你的输入 x 是 0-1 范围内的张量，如果你前面没有做 log 操作，就不需要 .exp()
        # 原代码有 .exp() 是因为它的输入经过了预处理
        raw_low_input = x[:, 0:3]

        # 1. 物理公式提取基础色彩图 (除以通道之和)
        color_map = raw_low_input / (raw_low_input.sum(dim=1, keepdims=True) + 1e-4)

        # 2. 计算噪声图 (梯度绝对值的最大值)
        dx, dy = self.gradient(color_map)
        noise_map = torch.max(torch.stack([dx.abs(), dy.abs()], dim=0), dim=0)[0]

        # 3. 将 原图、基础色彩图、噪声图 拼接送入网络
        fea = self.conv_first(torch.cat([x, color_map, noise_map], dim=1))
        fea = self.lrelu(fea)
        fea = self.conv_second(fea)

        # 为了降低计算量，原网络先做了一次下采样 (Maxpool)
        fea_head = F.max_pool2d(fea, 2)

        # 特征提取
        trunk = self.RRDB_trunk(fea_head)
        trunk = self.trunk_conv(trunk)

        # 残差连接
        fea_down2 = fea_head + trunk

        # 4. 上采样并输出精细化的不受光照影响的色彩图 g(x_l)
        refined_color_map = self.fine_tune_color_map(F.interpolate(fea_down2, scale_factor=2, mode='nearest'))

        return refined_color_map