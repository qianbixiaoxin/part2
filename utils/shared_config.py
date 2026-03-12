# File: utils/shared_config.py

# 定义所有可预测的物理参数的固定顺序。
# 这份配置将在物理增强模块和因果专家网络模块之间共享，以确保顺序一致。
PREDICTED_PARAMS_ORDER = [
    'gain',
    'gamma',
    'blur_sigma',
    'blur_angle',
    'noise_sigma_shot',
    'noise_sigma_read'
]

# 颜色校正矩阵 (CCM) 是一个 3x3 的矩阵，需要单独处理
CCM_FLAT_DIM = 9