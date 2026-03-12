import torch
from models.archs.FourLLIE_DAMoE import FourLLIE_DAMoE # 确保 CM_FourLLIE 在 archs 目录下

# Generator
def define_G(opt):
    which_model = opt['network_G']['which_model_G']
    if which_model == 'FourLLIE_DAMoE':
        # 保持原有逻辑
        from models.archs.FourLLIE_DAMoE import FourLLIE_DAMoE as G
        netG = G(nf=opt['network_G']['nf'])
    else:
        raise NotImplementedError('Generator model [{:s}] not recognized'.format(which_model))
    return netG
