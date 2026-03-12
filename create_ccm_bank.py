# File: create_ccm_bank.py
import numpy as np
import os

# --- 从 "Unprocessing" 论文官方代码中复制的字典 ---
CAMERA_LDR_MATRICES = {
    'Canon_5D_Mark_III': np.array([
        [1.0372, -0.3476, -0.1983],
        [-0.2443, 1.2335, 0.0385],
        [0.0010, 0.1345, 0.6489]
    ]),
    'Canon_EOS_1D_Mark_IV': np.array([
        [1.1969, -0.4042, -0.2227],
        [-0.3068, 1.3418, -0.0163],
        [-0.0010, 0.0633, 0.6122]
    ]),
    'Nikon_D800': np.array([
        [0.8509, -0.2643, -0.1328],
        [-0.2889, 1.2319, 0.0763],
        [-0.0139, 0.1771, 0.5847]
    ]),
    'Olympus_E-M10_Mark_II': np.array([
        [1.3323, -0.5694, -0.2115],
        [-0.2606, 1.3094, -0.0401],
        [0.0156, -0.1311, 0.8234]
    ]),
    'Sony_A7S_II': np.array([
        [1.3289, -0.4905, -0.2311],
        [-0.2797, 1.2583, 0.0335],
        [-0.0191, 0.2016, 0.5186]
    ]),
    'FUJIFILM_X-T1': np.array([
        [1.3789, -0.5684, -0.2324],
        [-0.2929, 1.2988, -0.0049],
        [0.0098, -0.2011, 0.7743]
    ]),
}
# ----------------------------------------------------


print("从 'Unprocessing' 论文代码库中提取的 CCM 字典:")
for name, matrix in CAMERA_LDR_MATRICES.items():
    print(f"- {name}")

# 将字典中的所有CCM矩阵提取出来并堆叠
ccm_list = [matrix for matrix in CAMERA_LDR_MATRICES.values()]
ccm_bank = np.stack(ccm_list, axis=0)

# 创建 assets 文件夹 (如果不存在)
output_dir = 'assets'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 保存为我们项目需要的文件
output_path = os.path.join(output_dir, 'ccm_bank.npy')
np.save(output_path, ccm_bank)

print(f"\n成功创建 ccm_bank.npy 文件！")
print(f"文件形状: {ccm_bank.shape}")
print(f"文件已保存至: {output_path}")

# 验证加载
loaded_bank = np.load(output_path)
print(f"验证加载成功，加载后的形状: {loaded_bank.shape}")