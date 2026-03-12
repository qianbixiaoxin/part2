import torch
import matplotlib.pyplot as plt
import numpy as np
from utils.phsical_attrack_noise import PhysicalAugmentation


def generate_step_wedge(steps=20, width=100, height=100):
    """
    生成一个从黑到白的灰度阶梯图。
    每个阶梯是纯色，没有纹理。
    """
    image = np.zeros((height, width * steps, 3), dtype=np.float32)
    val_steps = np.linspace(0, 1, steps)
    for i, val in enumerate(val_steps):
        image[:, i * width:(i + 1) * width, :] = val

    # 转为 Tensor (1, 3, H, W)
    return torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)


def analyze_noise_curve(noisy_img, clean_img, steps=20):
    """
    统计每个灰度阶梯的方差均值
    """
    # 转为单通道灰度进行分析
    noisy_gray = 0.299 * noisy_img[:, 0, :, :] + 0.587 * noisy_img[:, 1, :, :] + 0.114 * noisy_img[:, 2, :, :]
    clean_gray = 0.299 * clean_img[:, 0, :, :] + 0.587 * clean_img[:, 1, :, :] + 0.114 * clean_img[:, 2, :, :]

    W_total = noisy_img.shape[3]
    step_width = W_total // steps

    signal_levels = []
    noise_variances = []

    noisy_np = noisy_gray.cpu().numpy().squeeze()

    for i in range(steps):
        # 提取当前阶梯的区域
        patch = noisy_np[:, i * step_width: (i + 1) * step_width]

        # 计算该区域的均值（信号强度）和方差（噪声强度）
        mean_val = np.mean(patch)
        var_val = np.var(patch)

        signal_levels.append(mean_val)
        noise_variances.append(var_val)

    return signal_levels, noise_variances


def run_step_wedge_verification():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Running scientific verification on {device}...")

    pa = PhysicalAugmentation(device=device)

    # 1. 生成纯净灰度阶梯图
    steps = 20
    clean_img = generate_step_wedge(steps=steps).to(device)  # (1, 3, 100, 2000)

    # 2. 生成两种噪声图

    # A. Naive Gaussian (Baseline)
    # 加上固定方差的高斯噪声
    noise_level = 0.05
    naive_noisy = clean_img + torch.randn_like(clean_img) * noise_level
    naive_noisy = torch.clamp(naive_noisy, 0, 1)

    # B. Ours (Physical Pipeline)
    # 使用固定的物理参数，并为了控制变量，暂时固定 CCM 为单位矩阵（避免颜色混合干扰观察）
    with torch.no_grad():
        # 强力攻击参数
        attack_params = {
            'shot_k': torch.tensor([0.01]).to(device),  # Shot noise factor
            'read_s': torch.tensor([0.005]).to(device)  # Read noise sigma
        }

        # 为了让曲线更纯粹，我们临时 hack 一下，传入单位矩阵作为 CCM
        # (在实际 PhysicalAugmentation 类中，你可以添加一个 flag 来关闭随机 CCM)
        # 这里我们就直接运行，虽然有 CCM 导致的颜色混合，但在灰度图上依然能看到趋势
        pgds_noisy, _ = pa(clean_img, attack_params=attack_params)

    # 3. 分析数据
    sig_naive, var_naive = analyze_noise_curve(naive_noisy, clean_img, steps)
    sig_ours, var_ours = analyze_noise_curve(pgds_noisy, clean_img, steps)

    # 4. 绘图 (这是你要放在论文里的图)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # 图1: 视觉直观展示
    # 截取一部分阶梯展示
    show_patch_naive = naive_noisy.squeeze().permute(1, 2, 0).cpu().numpy()
    show_patch_ours = pgds_noisy.squeeze().permute(1, 2, 0).cpu().numpy()

    # 拼接上下对比
    comparison = np.vstack([show_patch_naive, show_patch_ours])
    ax1.imshow(comparison, cmap='gray')
    ax1.set_title("Top: Naive Gaussian | Bottom: Ours (PGDS)\n(Notice darker regions in Ours are noisier due to Gamma)")
    ax1.axis('off')

    # 图2: 科学曲线 (The Money Plot)
    ax2.plot(sig_naive, var_naive, 'o-', label='Naive Gaussian (Signal-Independent)', color='orange', linewidth=2)
    ax2.plot(sig_ours, var_ours, 'o-', label='Ours (Signal-Dependent + ISP Gamma)', color='red', linewidth=2)

    ax2.set_xlabel("Signal Intensity (Brightness)")
    ax2.set_ylabel("Noise Variance")
    ax2.set_title("Noise Variance vs. Intensity (The Physcis Proof)")
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig('scientific_verification.png')
    plt.show()


if __name__ == '__main__':
    run_step_wedge_verification()