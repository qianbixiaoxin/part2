import matplotlib.pyplot as plt
import numpy as np
from utils.phsical_attrack_noise import *

def verify_noise_statistics(aug_module, steps=20):
    """
    验证噪声是否符合 Poisson-Gaussian 分布
    """
    device = aug_module.device

    # 1. 创建梯度图 (B=1, C=3, H=100, W=100)
    # 创建一个纯灰度的梯度板
    x = torch.linspace(0, 1, 512, device=device).view(1, 1, 1, 512).expand(1, 3, 200, 512)

    # 2. 设定固定的 k 和 s
    # 比如 k=0.01, s=0.001 (注意：这对应代码中的 exp(log_val))
    fixed_k = torch.tensor([0.01], device=device)
    fixed_s = torch.tensor([0.005], device=device)  # read noise sigma

    # 3. 运行部分管线直到 Noise Injection
    # 需要 hack 一下你的类，或者手动调用内部函数
    with torch.no_grad():
        # 获取 CCM 和 WB (随机取一组即可)
        params = aug_module.sample_params(1)
        ccm, wb = params['ccm'], params['wb_gains']

        # Inverse ISP
        raw = aug_module.inverse_isp(x, ccm, wb)
        bayer = aug_module.mosaic(raw)

        # 多次采样以计算方差
        num_samples = 500
        noise_vars = []
        means = []

        # 对同一张图，加多次噪声，统计每个像素的时间维度的方差
        noisy_stack = []
        for _ in range(num_samples):
            n_bayer, _ = aug_module.apply_noise(bayer, fixed_k, fixed_s)
            noisy_stack.append(n_bayer)

        noisy_stack = torch.cat(noisy_stack, dim=0)  # (N, 1, H, W)

        # 计算每个像素点的 Mean 和 Variance
        pixel_mean = noisy_stack.mean(dim=0).flatten().cpu().numpy()
        pixel_var = noisy_stack.var(dim=0).flatten().cpu().numpy()

    # 4. 绘图
    plt.figure(figsize=(8, 6))
    # 为了显示清晰，随机采样部分点
    idx = np.random.choice(len(pixel_mean), 5000)
    plt.scatter(pixel_mean[idx], pixel_var[idx], s=1, alpha=0.3, label='Simulated Pixels')

    # 理论曲线 Var = k * x + s^2
    x_line = np.linspace(0, pixel_mean.max(), 100)
    y_line = fixed_k.item() * x_line + (fixed_s.item() ** 2)
    plt.plot(x_line, y_line, 'r-', linewidth=2, label=r'Theory: $\sigma^2 = kx + \sigma_r^2$')

    plt.title('Validation of Signal-Dependent Noise Model')
    plt.xlabel('Signal Intensity (Linear RAW)')
    plt.ylabel('Noise Variance')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

# 使用示例
aug = PhysicalAugmentation(device='cuda')
verify_noise_statistics(aug)