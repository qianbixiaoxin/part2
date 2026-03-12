import cv2
import numpy as np


def calculate_mae(pred_path, gt_path):
    """
    计算两张图像的像素级平均角误差 (Mean Angular Error, MAE)
    """
    # 1. 读取图像 (OpenCV默认读取为BGR，计算夹角时两张图通道顺序一致即可)
    img_pred = cv2.imread(pred_path)
    img_gt = cv2.imread(gt_path)

    if img_pred is None or img_gt is None:
        raise ValueError("无法读取图像，请检查路径是否正确。")

    if img_pred.shape != img_gt.shape:
        raise ValueError(f"两张图像的尺寸不一致！预测图: {img_pred.shape}, GT图: {img_gt.shape}")

    # 2. 转换为 float32 进行高精度计算，防止溢出
    pred_float = img_pred.astype(np.float32)
    gt_float = img_gt.astype(np.float32)

    # 3. 计算逐像素的点积
    # 沿着通道维度(axis=2)求和：R1*R2 + G1*G2 + B1*B2
    dot_product = np.sum(pred_float * gt_float, axis=2)

    # 4. 计算逐像素的模长 (即空间向量的长度/亮度)
    norm_pred = np.linalg.norm(pred_float, axis=2)
    norm_gt = np.linalg.norm(gt_float, axis=2)

    # 5. 掩码处理：避免除以 0 的情况
    # 在低光图像中很容易出现全黑的像素 [0, 0, 0]，模长为0会导致计算 NaN
    valid_mask = (norm_pred > 0) & (norm_gt > 0)

    # 6. 计算余弦相似度并进行微小的数值截断 (Clamp)
    # 限制在 [-1.0, 1.0] 之间，避免浮点数精度误差导致 arccos 报错
    cos_sim = dot_product[valid_mask] / (norm_pred[valid_mask] * norm_gt[valid_mask])
    cos_sim = np.clip(cos_sim, -1.0, 1.0)

    # 7. 通过反余弦求出角度 (并将弧度转换为度数)
    angles = np.arccos(cos_sim) * (180.0 / np.pi)

    # 8. 求全图有效像素的平均值
    if len(angles) == 0:
        return 0.0  # 极端情况：两张图都是全黑的

    mae = np.mean(angles)
    return mae


if __name__ == "__main__":
    # 使用示例
    input_image_path = "/home/zhongzx/workplace/RAW-Attrack-FourLLIE-Best-12-23/results/test/images/output/748.png"  # 替换为你的输入/预测图路径
    gt_image_path = "/home/zhongzx/data/LOLv1/Test_15/target/748.png"  # 替换为你的GT图路径

    try:
        mae_result = calculate_mae(input_image_path, gt_image_path)
        print(f"Mean Angular Error (MAE): {mae_result:.4f} degrees")
    except Exception as e:
        print(f"计算出错: {e}")