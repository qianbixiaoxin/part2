import os.path as osp
import torch
import torch.utils.data as data
import data.util as util
import torch.nn.functional as F
import random
import cv2
import numpy as np
import glob
import os
import functools

def read_img(env, path, size=None):
    """read image by cv2 or from lmdb
    return: Numpy float32, HWC, BGR, [0,1]"""
    if env is None:  # img
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if size is not None:
            img = cv2.resize(img, (size[0], size[1]))
            # img = cv2.resize(img, size)
    img = img.astype(np.float32) / 255.
    if img.ndim == 2:
        img = np.expand_dims(img, axis=2)
    # some images have 4 channels
    if img.shape[2] > 3:
        img = img[:, :, :3]
    return img


def read_img_seq(path, size=None):
    """Read a sequence of images from a given folder path
    Args:
        path (list/str): list of image paths/image folder path

    Returns:
        imgs (Tensor): size (T, C, H, W), RGB, [0, 1]
    """
    if type(path) is list:
        img_path_l = path
    else:
        img_path_l = sorted(glob.glob(os.path.join(path, '*')))
    img_l = [read_img(None, v, size) for v in img_path_l]
    # stack to Torch tensor
    imgs = np.stack(img_l, axis=0)
    try:
        imgs = imgs[:, :, :, [2, 1, 0]]
    except Exception:
        import ipdb; ipdb.set_trace()
    imgs = torch.from_numpy(np.ascontiguousarray(np.transpose(imgs, (0, 3, 1, 2)))).float()
    return imgs


def cmp(x, y):
    x_index = x.split('/')[-1]
    y_index = y.split('/')[-1]
    x_index = int(x_index)
    y_index = int(y_index)
    if x_index > y_index:
        return 1
    else:
        return -1


class ll_dataset(data.Dataset):
    def __init__(self, opt):
        super(ll_dataset, self).__init__()
        self.opt = opt
        self.GT_root, self.LQ_root = opt['dataroot_GT'], opt['dataroot_LQ']
        # 1. 新增：从配置中读取深度图的根目录 (允许为None)
        self.depth_root = opt.get('dataroot_depth', None)
        self.data_info = {'path_LQ': [], 'path_GT': [], 'folder': [], 'idx': [], 'border': []}
        # Generate data info and cache data
        self.imgs_LQ, self.imgs_GT = {}, {}
        # 2. 新增：初始化 depth 的字典
        if self.depth_root is not None:
            self.imgs_depth = {}

        subfolders_LQ = util.glob_file_list(self.LQ_root)
        subfolders_GT = util.glob_file_list(self.GT_root)
        subfolders_depth = util.glob_file_list(self.depth_root)

        count = 0
        for subfolder_LQ, subfolder_GT,subfolder_depth in zip(subfolders_LQ, subfolders_GT,subfolders_depth):
            subfolder_name = osp.basename(subfolder_LQ)

            img_paths_LQ = [subfolder_LQ]
            img_paths_GT = [subfolder_GT]
            # 3. 新增：获取深度图文件列表
            if self.depth_root is not None:
                img_paths_depth = [subfolder_depth]

            max_idx = len(img_paths_LQ)
            self.data_info['path_LQ'].extend(img_paths_LQ)  # list of path str of images
            self.data_info['path_GT'].extend(img_paths_GT)
            self.data_info['folder'].extend([subfolder_name] * max_idx)
            self.data_info['idx'].append('{}/{}'.format(count, len(subfolder_LQ)))

            self.imgs_LQ[subfolder_name] = img_paths_LQ
            self.imgs_GT[subfolder_name] = img_paths_GT
            # 4. 新增：映射 depth 文件路径
            if self.depth_root is not None:
                self.imgs_depth[subfolder_name] = img_paths_depth

            count += 1

    def __getitem__(self, index):
        folder = self.data_info['folder'][index]
        img_LQ_path = self.imgs_LQ[folder][0]
        img_GT_path = self.imgs_GT[folder][0]
        img_LQ_path = [img_LQ_path]
        img_GT_path = [img_GT_path]
        img_LQ_path_str = self.imgs_LQ[folder][0]

        # 1. 新增：读取深度图
        img_depth = None
        if self.depth_root is not None:
            img_depth_path = [self.imgs_depth[folder][0]]
            img_depth = util.read_img_seq(img_depth_path)[0]  # 返回 shape: [C, H, W]

            # 因为 read_img 默认会将图转为 RGB (3通道)
            # 深度图如果是单通道数据，我们提取出第一通道即可 -> shape: [1, H, W]
            if img_depth.shape[0] == 3:
                img_depth = img_depth[0:1, :, :]

        if self.opt['phase'] == 'train':
            img_LQ = util.read_img_seq(img_LQ_path)
            img_GT = util.read_img_seq(img_GT_path)
            img_LQ = img_LQ[0]
            img_GT = img_GT[0]

            LQ_size = self.opt['LQ_size']
            GT_size = self.opt['GT_size']
            _, H, W = img_GT.shape  # real img size

            rnd_h = random.randint(0, max(0, H - GT_size))
            rnd_w = random.randint(0, max(0, W - GT_size))
            img_LQ = img_LQ[:, rnd_h:rnd_h + GT_size, rnd_w:rnd_w + GT_size]
            img_GT = img_GT[:, rnd_h:rnd_h + GT_size, rnd_w:rnd_w + GT_size]
            # 新增：让深度图跟随同样的裁剪区域
            if img_depth is not None:
                img_depth = img_depth[:, rnd_h:rnd_h + GT_size, rnd_w:rnd_w + GT_size]

            img_LQ_l = [img_LQ]
            img_LQ_l.append(img_GT)

            # 新增：让深度图跟随同样的裁剪区域
            if img_depth is not None:
                img_LQ_l.append(img_depth)  # 把 depth 加入翻转/旋转列表
            rlt = util.augment_torch(img_LQ_l, self.opt['use_flip'], self.opt['use_rot'])
            img_LQ = rlt[0]
            img_GT = rlt[1]
            if img_depth is not None:
                img_depth = rlt[2]  # 解包出增强后的深度图

        elif self.opt['phase'] == 'test':
            img_LQ = util.read_img_seq(img_LQ_path)
            img_GT = util.read_img_seq(img_GT_path)
            img_LQ = img_LQ[0]
            img_GT = img_GT[0]

        else:
            img_LQ = util.read_img_seq(img_LQ_path)
            img_GT = util.read_img_seq(img_GT_path)
            img_LQ = img_LQ[0]
            img_GT = img_GT[0]

        img_nf = img_LQ.permute(1, 2, 0).numpy() * 255.0
        img_nf = cv2.blur(img_nf, (5, 5))
        img_nf = img_nf * 1.0 / 255.0
        img_nf = torch.Tensor(img_nf).float().permute(2, 0, 1)

        ret_dict = {
            'LQs': img_LQ,
            'GT': img_GT,
            'depth': img_depth,
            'nf': img_nf,
            'folder': folder,
            'idx': self.data_info['idx'][index],
            'border': 0,
            'LQ_path': img_LQ_path_str
        } # 新增：将深度图加入返回的字典中
        if img_depth is not None:
            ret_dict['depth'] = img_depth

        return ret_dict


    def __len__(self):
        return len(self.data_info['path_LQ'])
