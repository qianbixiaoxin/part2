import logging
from collections import OrderedDict

import torch
import torch.nn as nn
from torch.nn.parallel import DataParallel, DistributedDataParallel
import models.networks as networks
import models.lr_scheduler as lr_scheduler
from models.base_model import BaseModel
from models.loss import CharbonnierLoss, VGGLoss, VGG19_Extractor
import torch.nn.functional as F

from utils.phsical_attrack_noise import PhysicalAugmentation
from models.archs.LowFreqColorLoss import LowFreqColorLoss

logger = logging.getLogger('base')

class enhancement_model(BaseModel):
    def __init__(self, opt):
        super(enhancement_model, self).__init__(opt)

        if opt['dist']:
            self.rank = torch.distributed.get_rank()
        else:
            self.rank = -1  # non dist training
        train_opt = opt['train']

        # 初始化物理攻击模块 (PGDS)
        self.pgds = PhysicalAugmentation(device=self.device)
        # 初始化 Loss 模块，如果你想用 GAN 模式，就传 mode='gan'
        self.color_criterion = LowFreqColorLoss(mode='gan').cuda()

        # 【新增】：如果处于 gan 模式，必须为 Loss 模块里的判别器单独建一个优化器！
        if self.color_criterion.mode == 'gan':
            self.optimizer_D = torch.optim.Adam(self.color_criterion.discriminator.parameters(), lr=1e-4, betas=(0.5, 0.999))

        # define network and load pretrained models
        self.netG = networks.define_G(opt).to(self.device)
        if opt['dist']:
            self.netG = DistributedDataParallel(self.netG, device_ids=[torch.cuda.current_device()])
        else:
            self.netG = DataParallel(self.netG)
        # print network
        self.print_network()
        self.load()

        if self.is_train:
            self.netG.train()
            # 2. 冻结所有名字中包含 'color_comprehension' 的参数权重（切断反向传播）
            # for name, param in self.netG.named_parameters():
            #     if 'color_comprehension' in name:
            #         param.requires_grad = False
            #
            # # 3. 强制把对应的子模块设为验证模式（关闭 Dropout，冻结 BN 层的滑动平均统计）
            # # 【极其重要】这一步必须放在 self.netG.train() 之后！
            # for name, module in self.netG.named_modules():
            #     if 'color_comprehension' in name:
            #         module.eval()

            #### loss
            loss_type = train_opt['pixel_criterion']
            if loss_type == 'l1':
                self.cri_pix = nn.L1Loss().to(self.device)
            elif loss_type == 'l2':
                self.cri_pix = nn.MSELoss(reduction='sum').to(self.device)
            elif loss_type == 'cb':
                self.cri_pix = CharbonnierLoss().to(self.device)
            else:
                raise NotImplementedError('Loss type [{:s}] is not recognized.'.format(loss_type))
            self.l_pix_w = train_opt['pixel_weight']
            self.cri_pix_ill = nn.MSELoss(reduction='sum').to(self.device)
            self.cri_pix_ill2 = nn.MSELoss(reduction='sum').to(self.device)
            self.cri_param = nn.MSELoss().to(self.device)
            self.cri_vgg = VGGLoss().to(self.device)
            self.cri_noise_vgg = ContrastiveLoss().to(self.device)
            self.cri_noise_vgg_margin = NoiseAdaptiveCRLoss().to(self.device)
            self.cri_noise_vgg_tri_margin = LogRatioDynamicLoss().to(self.device)
            self.cri_noise_vgg_margin_new = ContrastiveLossMargin().to(self.device)

            #### optimizers
            wd_G = train_opt['weight_decay_G'] if train_opt['weight_decay_G'] else 0
            if train_opt['ft_tsa_only']:
                normal_params = []
                tsa_fusion_params = []
                for k, v in self.netG.named_parameters():
                    if v.requires_grad:
                        if 'tsa_fusion' in k:
                            tsa_fusion_params.append(v)
                        else:
                            normal_params.append(v)
                    else:
                        if self.rank <= 0:
                            logger.warning('Params [{:s}] will not optimize.'.format(k))
                optim_params = [
                    {  # add normal params first
                        'params': normal_params,
                        'lr': train_opt['lr_G']
                    },
                    {
                        'params': tsa_fusion_params,
                        'lr': train_opt['lr_G']
                    },
                ]
            else:
                optim_params = []
                for k, v in self.netG.named_parameters():
                    if v.requires_grad:
                        optim_params.append(v)
                    else:
                        if self.rank <= 0:
                            logger.warning('Params [{:s}] will not optimize.'.format(k))

            self.optimizer_G = torch.optim.Adam(optim_params, lr=train_opt['lr_G'],
                                                weight_decay=wd_G,
                                                betas=(train_opt['beta1'], train_opt['beta2']))
            self.optimizers.append(self.optimizer_G)

            #### schedulers
            if train_opt['lr_scheme'] == 'MultiStepLR':
                for optimizer in self.optimizers:
                    self.schedulers.append(
                        lr_scheduler.MultiStepLR_Restart(optimizer, train_opt['lr_steps'],
                                                         restarts=train_opt['restarts'],
                                                         weights=train_opt['restart_weights'],
                                                         gamma=train_opt['lr_gamma'],
                                                         clear_state=train_opt['clear_state']))
            elif train_opt['lr_scheme'] == 'CosineAnnealingLR_Restart':
                for optimizer in self.optimizers:
                    self.schedulers.append(
                        lr_scheduler.CosineAnnealingLR_Restart(
                            optimizer, train_opt['T_period'], eta_min=train_opt['eta_min'],
                            restarts=train_opt['restarts'], weights=train_opt['restart_weights']))
            else:
                raise NotImplementedError()

            self.log_dict = OrderedDict()

    def feed_data(self, data, need_GT=True):
        self.var_L = data['LQs'].to(self.device)
        self.nf = data['nf'].to(self.device)
        self.depth = data['depth'].to(self.device)
        if need_GT:
            self.real_H = data['GT'].to(self.device)

    def set_params_lr_zero(self):
        # fix normal module
        self.optimizers[0].param_groups[0]['lr'] = 0

    def optimize_parameters(self, step):
        if self.opt['train']['ft_tsa_only'] and step < self.opt['train']['ft_tsa_only']:
            self.set_params_lr_zero()

        self.optimizer_G.zero_grad()
        # 2. 冻结所有名字中包含 'color_comprehension' 的参数权重（切断反向传播）
        # for name, param in self.netG.named_parameters():
        #     if 'color_comprehension' in name:
        #         param.requires_grad = False
        #
        # # 3. 强制把对应的子模块设为验证模式（关闭 Dropout，冻结 BN 层的滑动平均统计）
        # # 【极其重要】这一步必须放在 self.netG.train() 之后！
        # for name, module in self.netG.named_modules():
        #     if 'color_comprehension' in name:
        #         module.eval()

        # ===========================================================
        # Phase 1: Attack & Supervision (负样本流 - 强噪声)
        # ===========================================================
        with torch.no_grad():
            # 采样攻击参数 (通常较大，模拟恶劣环境)
            attack_params = self.pgds.sample_params(self.real_H.shape[0])
            # 生成负样本: GT (real_H) -> Unprocess -> 加噪 -> Reprocess -> img_neg
            img_neg, _ = self.pgds(self.real_H, attack_params)
            # 构造 GT 标签
            p_shot_gt = attack_params['shot_k']
            p_read_gt = attack_params['read_s']
            params_gt = torch.cat([p_shot_gt, p_read_gt], dim=1).to(self.device)
            margin = (params_gt.sum(dim=1, keepdim=True) * 0.1).view(-1, 1, 1, 1)

        # 预测器前向 (负样本)
        if isinstance(self.netG, (DataParallel, DistributedDataParallel)):
            params_pred_neg = self.netG.module.noise_predictor(img_neg)
        else:
            params_pred_neg = self.netG.noise_predictor(img_neg)

        l_pred_sup = self.cri_param(params_pred_neg, params_gt) * 10.0

        # ===========================================================
        # Phase 2: Main Task (真实样本流)
        # ===========================================================
        self.fake_H, self.fake_Amp, self.fake_H_s1, self.snr, self.params_pred_real, self.coloradd = self.netG(self.var_L,self.depth)

        # ==========================================
        # 第一步：训练判别器 (仅 GAN 模式需要)
        # ==========================================
        if self.color_criterion.mode == 'gan':
            self.optimizer_D.zero_grad()

            # 前向传播 (不需要记录主网络的梯度)
            with torch.no_grad():
                _,_,_,_,_, pred_color = self.netG(self.var_L,self.depth)

            # 计算判别器 Loss 并反向传播
            loss_D = self.color_criterion.compute_D_loss(pred_color, self.real_H)
            loss_D.backward()
            self.optimizer_D.step()

        # ===========================================================
        # Phase 3: Consistency (基于 PGDS 的一致性扰动)
        # ===========================================================
        # 1. 构造微小的扰动参数
        # 我们只增加 Read Noise (高斯)，Shot Noise 设为 0 或者极小
        # 因为在真实低光图上再加 Shot Noise (依赖信号) 物理上比较复杂，
        # 且我们希望主要验证预测器对加性噪声的敏感度。
        bs = self.var_L.shape[0]
        # 构造 params 字典，格式需与 pgds.sample_params 返回的一致
        perturb_params = {}
        # Shot noise 增量设为 0 (或者极小值)
        perturb_params['shot_k'] = torch.zeros(bs, 1, device=self.device)
        # Read noise 增量: 随机小高斯 [0.01, 0.05]
        sigma_add = (torch.rand(bs, 1, device=self.device) * 0.04 + 0.01)
        perturb_params['read_s'] = sigma_add

        # 2. 调用 PGDS 进行同源加噪 (关键修改)
        # 输入: 真实低光图 var_L (作为 Clean Base)
        # 操作: var_L -> Unprocess -> Add 'perturb_params' -> Reprocess -> var_L_perturb
        # 注意: 这里一定要用 no_grad，防止梯度传回 PGDS 内部
        with torch.no_grad():
            var_L_perturb, _ = self.pgds(self.var_L, perturb_params)

        # 3. 再次预测 (独立预测器)
        if isinstance(self.netG, (DataParallel, DistributedDataParallel)):
            params_pred_perturb = self.netG.module.noise_predictor(var_L_perturb)
        else:
            params_pred_perturb = self.netG.noise_predictor(var_L_perturb)

        # 4. 构建物理约束目标
        sigma_s_real = self.params_pred_real[:, 0:1]
        sigma_r_real = self.params_pred_real[:, 1:2]
        # 目标:
        # Shot noise: 理论上不应改变 (因为我们只加了 Read noise)
        target_s = sigma_s_real.detach()
        # Read noise: 遵循方差叠加
        # 注意: PGDS 内部加噪是在 Linear RAW 域进行的，符合 physics
        # 所以预测器应该能检测到 noise level 的增加
        target_r = torch.sqrt(sigma_r_real.pow(2) + sigma_add.pow(2)).detach()
        target_params_perturb = torch.cat([target_s, target_r], dim=1)
        # Loss: 一致性
        l_consist = self.cri_param(params_pred_perturb, target_params_perturb) * 5.0

        # 色彩先验损失
        l_colormap = self.color_criterion(self.coloradd,self.real_H)

        # ===========================================================
        # Phase 4: Loss Aggregation
        # ===========================================================
        l_pix = self.l_pix_w * self.cri_pix(self.fake_H, self.real_H)
        #l_amp = self.l_pix_w * self.cri_pix_ill(self.fake_Amp, self.real_Amp) * 0.01
        #l_vgg = self.l_pix_w * self.cri_vgg(self.fake_H, self.real_H) * 0.1

        #dist_pos = torch.mean(torch.abs(self.fake_H - self.real_H), dim=[1, 2, 3], keepdim=True)
        #dist_neg = torch.mean(torch.abs(self.fake_H - img_neg), dim=[1, 2, 3], keepdim=True)
        #l_contrast = torch.mean(torch.nn.functional.relu(dist_pos - dist_neg + margin)) * 0.1
        #l_contrast = self.cri_noise_vgg(self.fake_H, self.real_H, img_neg) * 0.1
        l_contrast = self.cri_noise_vgg_margin_new(self.fake_H, self.real_H, img_neg, params_gt)
        #l_contrast = self.cri_noise_vgg_tri_margin(self.fake_H, self.real_H, img_neg, params_gt) * 0.1
        
        l_final = l_pix  + l_pred_sup  + l_consist + l_contrast + l_colormap

        l_final.backward()

        torch.nn.utils.clip_grad_norm_(self.netG.parameters(), 0.01)
        self.optimizer_G.step()

        # Update Logs
        self.log_dict['l_pix'] = l_pix.item()
        #self.log_dict['l_amp'] = l_amp.item()
        self.log_dict['l_pred'] = l_pred_sup.item()
        self.log_dict['l_cons'] = l_consist.item()  # Log consistency loss
        self.log_dict['l_cont'] = l_contrast.item()
        self.log_dict['l_color'] = l_colormap.item()




        # _, _, H, W = self.real_H.shape
        # image_fft = torch.fft.fft2(self.real_H, norm='backward')
        # self.real_Amp = torch.abs(image_fft)
        # self.real_Pha = torch.angle(image_fft)
        # out_fft = torch.fft.fft2(self.fake_H, norm='backward')
        # self.fake_Pha = torch.angle(out_fft)
        #
        # l_pix = self.l_pix_w * self.cri_pix(self.fake_H, self.real_H)
        # # l_pix_amp = self.l_pix_w * self.cri_pix(self.fake_H_s1, self.real_H) * 0.5
        # l_amp = self.l_pix_w * self.cri_pix_ill(self.fake_Amp, self.real_Amp) * 0.01
        # # l_pha = self.l_pix_w * self.cri_pix_ill2(self.fake_Pha, self.real_Pha) * 0.01
        # l_vgg = self.l_pix_w * self.cri_vgg(self.fake_H, self.real_H) * 0.1
        # l_final = l_pix + l_amp + l_vgg # +l_pha  # + l_amp + l_pix_amp # + l_pix_amp +l_pha # + l_vgg + l_amp
        # l_final.backward()
        # torch.nn.utils.clip_grad_norm_(self.netG.parameters(), 0.01)
        # self.optimizer_G.step()
        # self.log_dict['l_pix'] = l_pix.item()
        # # self.log_dict['l_pix_amp'] = l_pix_amp.item()
        # self.log_dict['l_amp'] = l_amp.item()
        # self.log_dict['l_vgg'] = l_vgg.item()
        # # self.log_dict['l_pha'] = l_pha.item()

    def test(self):
        self.netG.eval()
        with torch.no_grad():
            self.fake_H, self.fake_Amp, self.fake_H_s1, self.snr, self.params_pred_real, self.coloradd= self.netG(self.var_L,self.depth)
        self.netG.train()

    def get_current_log(self):
        return self.log_dict

    def get_current_visuals(self, need_GT=True):
        out_dict = OrderedDict()


        out_dict['LQ'] = self.var_L.detach()[0].float().cpu()
        out_dict['rlt'] = self.fake_H.detach()[0].float().cpu()
        out_dict['rlt_s1'] = self.fake_H_s1.detach()[0].float().cpu()
        out_dict['rlt2'] = self.nf.detach()[0].float().cpu()
        out_dict['coloradd'] = self.coloradd.detach()[0].float().cpu()
        if need_GT:
            out_dict['GT'] = self.real_H.detach()[0].float().cpu()

        del self.real_H
        del self.nf
        del self.var_L
        del self.fake_H
        torch.cuda.empty_cache()
        return out_dict

    def print_network(self):
        s, n = self.get_network_description(self.netG)
        if isinstance(self.netG, nn.DataParallel):
            net_struc_str = '{} - {}'.format(self.netG.__class__.__name__,
                                             self.netG.module.__class__.__name__)
        else:
            net_struc_str = '{}'.format(self.netG.__class__.__name__)
        if self.rank <= 0:
            logger.info('Network G structure: {}, with parameters: {:,d}'.format(net_struc_str, n))
            logger.info(s)

    def load(self):
        load_path_G = self.opt['path']['pretrain_model_G']
        if load_path_G is not None:
            logger.info('Loading model for G [{:s}] ...'.format(load_path_G))
            # self.load_network(load_path_G, self.netG, self.opt['path']['strict_load'])

            # 1. 加载预训练字典
            pretrained_dict = torch.load(load_path_G)
            if 'params' in pretrained_dict:
                pretrained_dict = pretrained_dict['params']
            elif 'state_dict' in pretrained_dict:
                pretrained_dict = pretrained_dict['state_dict']

            # 2. 获取当前网络的字典 (带有 module. 前缀)
            model_dict = self.netG.state_dict()

            # 3. 指定你想加载的模块名 (不带 module.)
            target_modules = ['color_comprehension.']

            filtered_dict = {}
            for k, v in pretrained_dict.items():
                # 判断当前层是否属于你要加载的模块
                if any(k.startswith(prefix) for prefix in target_modules):

                    # ⚠️ 核心修复：手动拼上 'module.' 前缀去当前网络里找
                    current_net_key = 'module.' + k

                    # 检查带 module 的名字是否存在于当前网络，且形状一致
                    if current_net_key in model_dict and v.shape == model_dict[current_net_key].shape:
                        # 加入到过滤后的字典中（注意这里的 key 要用带有 module 的，这样才能加载进去）
                        filtered_dict[current_net_key] = v

            print(f"成功筛选出 {len(filtered_dict)} 层 color_comprehension 的参数！")

            # 4. 更新当前网络字典并加载
            model_dict.update(filtered_dict)
            self.netG.load_state_dict(model_dict, strict=False)

            print("模块部分加载完成！")

    def save(self, iter_label):
        self.save_network(self.netG, 'G', iter_label)
        
        
        
class ContrastiveLoss(nn.Module):
    def __init__(self, weight=0.1):
        super(ContrastiveLoss, self).__init__()
        self.vgg = VGG19_Extractor().cuda() # 确保 VGG 在 GPU 上
        self.l1 = nn.L1Loss()
        self.weight = weight

    def forward(self, anchor, positive, negative):
        """
        anchor:   增强网络的输出 (Restored Image)
        positive: 真值 (GT)
        negative: 原始输入 或 你的攻击样本 (var_L / var_L_perturb)
        """
        
        # 1. 提取特征 (返回的是一个列表，包含不同深度的 Feature Maps)
        # positive 和 negative 不需要梯度，用 detach 节省显存
        with torch.no_grad():
            feat_p = self.vgg(positive.detach())
            feat_n = self.vgg(negative.detach())
        
        feat_a = self.vgg(anchor)

        loss = 0
        # 2. 遍历每一层特征计算对比损失
        for fa, fp, fn in zip(feat_a, feat_p, feat_n):
            d_ap = self.l1(fa, fp)
            d_an = self.l1(fa, fn)
            
            # CR Loss 公式: d(a, p) / (d(a, n) + epsilon)
            # 我们希望 Anchor 离 Positive 越近越好(分子小)，离 Negative 越远越好(分母大)
            loss += d_ap / (d_an + 1e-7)

        return loss * self.weight


class NoiseAdaptiveCRLoss(nn.Module):
    def __init__(self, weight=0.1, scale_factor=0.5):
        super(NoiseAdaptiveCRLoss, self).__init__()
        self.vgg = VGG19_Extractor().cuda()
        self.l1 = nn.L1Loss()
        self.weight = weight
        self.scale_factor = scale_factor  # 控制噪声参数对权重的放大程度

    def forward(self, anchor, positive, negative, noise_params):
        """
        anchor:   out_noise (Restored)
        positive: mag_image / target (GT)
        negative: var_L_perturb (Attacked Input)
        noise_params: [B, 2] (Shot, Read)
        """

        # 1. 计算动态权重 (Dynamic Weighting)
        # 使用 L2 范数计算噪声模长 [B, 1]
        noise_mag = torch.norm(noise_params, p=2, dim=1, keepdim=True)

        # 权重 w = 1 + alpha * noise_level
        # 强噪声样本的 w 会变大，增加了该样本对总 Loss 的贡献
        adaptive_weight = 1.0 + self.scale_factor * noise_mag

        # 2. 提取特征
        with torch.no_grad():
            feat_p = self.vgg(positive.detach())
            feat_n = self.vgg(negative.detach())
        feat_a = self.vgg(anchor)

        loss = 0
        # 3. 计算加权 CR Loss
        for fa, fp, fn in zip(feat_a, feat_p, feat_n):
            # 计算每张图的平均 L1 距离 [B]
            d_ap = torch.mean(torch.abs(fa - fp), dim=[1, 2, 3])
            d_an = torch.mean(torch.abs(fa - fn), dim=[1, 2, 3])

            # 基础 CR Ratio
            ratio = d_ap / (d_an + 1e-7)

            # 【核心改进】应用噪声加权
            # 此时 adaptive_weight 需要广播到 [B]
            weighted_ratio = ratio * adaptive_weight.view(-1)

            loss += torch.mean(weighted_ratio)

        return loss * self.weight
        
class LogRatioDynamicLoss(nn.Module):
    def __init__(self, weight=0.1, scale_factor=0.5):
        super(LogRatioDynamicLoss, self).__init__()
        self.vgg = VGG19_Extractor().cuda()
        self.l1 = nn.L1Loss()
        self.weight = weight
        self.scale_factor = scale_factor 

    def forward(self, anchor, positive, negative, noise_params):
        """
        anchor:   out_noise
        positive: target
        negative: var_L_perturb
        noise_params: [B, 2]
        """
        
        # 1. 计算动态 Margin
        # 使用 L2 范数，并增加一个非线性映射(tanh)防止 margin 过大
        # 建议 margin 范围控制在 0.1 ~ 0.5 之间
        noise_mag = torch.norm(noise_params, p=2, dim=1, keepdim=True)
        dynamic_margin = self.scale_factor * noise_mag # [B, 1]
        
        # 2. 提取特征
        with torch.no_grad():
            feat_p = self.vgg(positive.detach())
            feat_n = self.vgg(negative.detach())
        feat_a = self.vgg(anchor)

        loss = 0
        epsilon = 1e-6 # 防止 log(0)
        
        # 3. 计算 Log-Ratio Loss
        for fa, fp, fn in zip(feat_a, feat_p, feat_n):
            # 计算每张图的平均 L1 距离 [B]
            d_ap = torch.mean(torch.abs(fa - fp), dim=[1, 2, 3]) 
            d_an = torch.mean(torch.abs(fa - fn), dim=[1, 2, 3]) 
            
            # 【核心修改】转入 Log 空间
            # 原始 CR: d_ap / d_an
            # Log  CR: log(d_ap) - log(d_an)
            # 约束目标: log(d_an) > log(d_ap) + margin
            # 即: log(d_ap) - log(d_an) + margin < 0
            
            log_d_ap = torch.log(d_ap + epsilon)
            log_d_an = torch.log(d_an + epsilon)
            
            # 广播 margin 到当前 batch
            margin = dynamic_margin.view(-1)
            
            # Hinge Loss 形式
            current_loss = F.relu(log_d_ap - log_d_an + margin)
            
            loss += torch.mean(current_loss)

        return loss * self.weight
        
        
class ContrastiveLossMargin(nn.Module):
    def __init__(self, weight=0.1, margin_scale=0.1):
        super(ContrastiveLossMargin, self).__init__()
        self.vgg = VGG19_Extractor().cuda() 
        self.l1 = nn.L1Loss()
        self.weight = weight
        # 新增 scale 参数，用于将噪声参数映射到 VGG 特征距离的尺度
        # 建议设小一点 (0.05 ~ 0.2)，因为 VGG 特征距离通常数值不大
        self.margin_scale = margin_scale 

    def forward(self, anchor, positive, negative, noise_params):
        """
        anchor:   增强网络的输出
        positive: GT
        negative: 攻击样本 (var_L_perturb)
        noise_params: [B, 2] (Shot, Read) -> 你的核心创新点输入
        """
        
        # 1. 计算动态 Margin (你的核心创新)
        # 使用 L2 范数代表总噪声强度
        # [B, 2] -> [B, 1]
        noise_mag = torch.norm(noise_params, p=2, dim=1, keepdim=True)
        
        # 映射到 VGG 距离尺度
        dynamic_margin = noise_mag * self.margin_scale

        # 2. 提取特征
        with torch.no_grad():
            feat_p = self.vgg(positive.detach())
            feat_n = self.vgg(negative.detach())
        feat_a = self.vgg(anchor)

        loss = 0
        
        # 3. 遍历每一层
        for fa, fp, fn in zip(feat_a, feat_p, feat_n):
            # 计算平均 L1 距离 [B]
            d_ap = torch.mean(torch.abs(fa - fp), dim=[1, 2, 3])
            d_an = torch.mean(torch.abs(fa - fn), dim=[1, 2, 3])
            
            # 【核心微调】: 减去 Margin，设立禁区
            # margin 需要广播到 [B]
            current_margin = dynamic_margin.view(-1)
            
            # 如果 d_an < margin，分母极其小，Loss 变大，强迫 d_an 变大
            # 如果 d_an > margin，分母正常，Loss 正常优化
            # 使用 ReLU 保证分母非负
            d_an_clipped = F.relu(d_an - current_margin)
            
            # CR Loss 公式保持不变
            loss += d_ap / (d_an_clipped + 1e-7)

        return torch.mean(loss) * self.weight 