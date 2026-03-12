# In file: models/archs/causal_expert.py

import torch
import torch.nn as nn
import torch.nn.functional as F

# ===================================================================
# 1. 专家网络 (FeatureExpert) - 无需修改
# ===================================================================
class FeatureExpert(nn.Module):
    """一个独立的特征域恢复专家网络。"""
    def __init__(self, nf=64):
        super(FeatureExpert, self).__init__()
        self.expert_conv = nn.Sequential(
            nn.Conv2d(nf, nf, 3, 1, 1),
            nn.ReLU(True),
            nn.Conv2d(nf, nf, 3, 1, 1)
        )
    def forward(self, x):
        return x + self.expert_conv(x)


# ===================================================================
# 2. 查询网络 (QueryNetwork) - 无需修改
# ===================================================================
class QueryNetwork(nn.Module):
    def __init__(self, feat_channels, num_params=7):
        super(QueryNetwork, self).__init__()
        ch_fea, ch_L2, ch_L3 = feat_channels
        self.from_fea = nn.Conv2d(ch_fea, 32, 1, 1, 0)
        self.from_L2 = nn.Conv2d(ch_L2, 32, 1, 1, 0)
        self.from_L3 = nn.Conv2d(ch_L3, 32, 1, 1, 0)
        self.downsample = nn.AvgPool2d(2)
        self.regressor = nn.Sequential(
            nn.Conv2d(32 * 3, 128, 3, 1, 1), nn.LeakyReLU(0.1, True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 64), nn.LeakyReLU(0.1, True),
            nn.Linear(64, num_params)
        )
    def forward(self, fea, fea_L2, fea_L3):
        h, w = fea.shape[2:]
        p_fea = self.from_fea(fea)
        p_L2 = self.downsample(self.from_L2(fea_L2))
        p_L3 = self.downsample(self.downsample(self.from_L3(fea_L3)))
        p_L2 = F.interpolate(p_L2, size=(h, w), mode='bilinear', align_corners=False)
        p_L3 = F.interpolate(p_L3, size=(h, w), mode='bilinear', align_corners=False)
        combined_feat = torch.cat([p_fea, p_L2, p_L3], dim=1)
        theta_hat = self.regressor(combined_feat)
        return theta_hat


# ===================================================================
# 3. CausalExpert 主模块 - 【核心修改】
# ===================================================================
class CausalExpert(nn.Module):
    def __init__(self, nf=64, num_experts=3, num_params=7, num_params_for_gating=2):
        super(CausalExpert, self).__init__()
        self.num_experts = num_experts
        self.query_net = QueryNetwork(feat_channels=[nf, nf, nf], num_params=num_params)
        self.nlm_predictor = nn.Sequential(
            nn.Conv2d(nf, 32, 3, 1, 1),
            nn.ReLU(True),
            nn.Conv2d(32, 1, 1, 1, 0)
        )
        self.experts = nn.ModuleList([FeatureExpert(nf) for _ in range(self.num_experts)])
        self.router = nn.Sequential(
            nn.Linear(num_params_for_gating, 16),
            nn.ReLU(True),
            nn.Linear(16, self.num_experts)
        )
        self.theta_noise_indices = [1, 2]

    def forward(self, fea, fea_L2, fea_L3):
        # 1. 查询网络预测参数
        theta_hat = self.query_net(fea, fea_L2, fea_L3)

        # 2. 预测噪声水平图
        nlm_hat_low_res = self.nlm_predictor(fea)

        # === 【核心修改】: 将低分辨率噪声图上采样回原始特征尺寸 ===
        # fea 是下采样4倍的特征, 其尺寸是 (B, C, H/4, W/4)
        # 我们需要将 nlm_hat 上采样到与 GT 同尺寸，也就是输入图像 x 的尺寸。
        # 但 CausalExpert 看不到 x, 它只能看到 fea。所以正确的做法是让调用者(CM_FourLLIE)来处理。
        # 不，更好的设计是让 CausalExpert 知道原始尺寸。
        # 让我们重新思考：fea 的尺寸是 H/4, W/4。那 nlm_hat 也应该是 H/4, W/4。
        # 而 GT 噪声图 nlm_gt 是 H, W。所以必须有一个地方做尺度对齐。
        # 最好的地方就是在这里，预测完 nlm_hat 之后，立刻将其上采样。
        # 但是，要上采样到多大？应该上采样到跟 GT 一个尺寸。
        # CM_FourLLIE 有原始输入x，知道原始尺寸H,W。它应该把H,W传给 CausalExpert。
        # 让我们修改 CausalExpert 的 forward 签名。
        #
        # 更好的方法：保持 CausalExpert 签名不变，让 CM_FourLLIE 在调用后处理。
        #
        # 再次权衡：不，这会破坏封装。CausalExpert 的职责就是输出可用的东西。
        # 它应该负责对齐。既然它是在 fea (H/4, W/4) 上预测的，那么它就应该上采样 4 倍。
        h_fea, w_fea = fea.shape[2:]
        nlm_hat = F.interpolate(nlm_hat_low_res, size=(h_fea * 4, w_fea * 4), mode='bilinear', align_corners=False)
        # =========================================================

        # 3. MoE 路由与特征融合
        theta_noise = theta_hat[:, self.theta_noise_indices]
        expert_weights_logits = self.router(theta_noise)
        expert_weights = F.softmax(expert_weights_logits, dim=1)
        expert_outputs = [expert(fea) for expert in self.experts]
        expert_outputs_stack = torch.stack(expert_outputs, dim=1)
        weights_reshaped = expert_weights.view(-1, self.num_experts, 1, 1, 1)
        purified_fea = torch.sum(expert_outputs_stack * weights_reshaped, dim=1)

        # 返回的是已经上采样好的 nlm_hat
        return purified_fea, theta_hat, nlm_hat, expert_weights