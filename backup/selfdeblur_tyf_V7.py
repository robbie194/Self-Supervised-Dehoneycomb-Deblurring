
from __future__ import print_function
import argparse
import os
import glob
import sys
import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from skimage.io import imsave
import warnings
from tqdm import tqdm
from torch.optim.lr_scheduler import MultiStepLR

from loss.TVLoss import TVLoss
from networks.skip import skip
from networks.fcn import fcn
from utils.common_utils import *

"""
2025.12.18 
新的策略， 增加S/R结构

"""

class PhysicsPSF(nn.Module):
    """
    Minimal physics-guided radial PSF: 2-Gaussian mixture (non-negative, normalized, rotationally symmetric).

    k(r) ∝ α·exp(-r^2/(2σ1^2)) + (1-α)·exp(-r^2/(2σ2^2)), with σ2 = σ1 + softplus(Δ) > σ1, α ∈ (0,1).
    Returns kernel of shape (1,1,Kh,Kw) normalized to sum=1.
    """
    def __init__(self, ksize_hw=(21, 21), init_sigma1=1.6, init_delta=1.6, init_alpha=0.9, eps=1e-6):
        super().__init__()
        self.kh, self.kw = int(ksize_hw[0]), int(ksize_hw[1])
        self.eps = eps
        # precompute r^2 grid centered at (K-1)/2
        yc = (self.kh - 1) / 2.0
        xc = (self.kw - 1) / 2.0
        ys = torch.arange(self.kh).float() - yc
        xs = torch.arange(self.kw).float() - xc
        yy, xx = torch.meshgrid(ys, xs)
        r2 = yy.pow(2) + xx.pow(2)
        self.register_buffer('r2', r2)

        # initialize raw params via inverse transforms
        def inv_softplus(v):
            v = torch.tensor(float(v))
            return torch.log(torch.expm1(v))

        def inv_sigmoid(a):
            a = float(a)
            a = max(1e-6, min(1-1e-6, a))
            return torch.tensor(np.log(a / (1 - a)), dtype=torch.float32)

        self.sigma1_raw = nn.Parameter(inv_softplus(init_sigma1 - eps))
        self.delta_raw = nn.Parameter(inv_softplus(init_delta))
        self.alpha_raw = nn.Parameter(inv_sigmoid(init_alpha))

    def params(self):
        sigma1 = F.softplus(self.sigma1_raw) + self.eps
        sigma2 = sigma1 + F.softplus(self.delta_raw)
        alpha = torch.sigmoid(self.alpha_raw)
        return sigma1, sigma2, alpha

    def forward(self):
        sigma1, sigma2, alpha = self.params()
        k1 = torch.exp(-self.r2 / (2.0 * (sigma1 ** 2)))
        k2 = torch.exp(-self.r2 / (2.0 * (sigma2 ** 2)))
        k = alpha * k1 + (1.0 - alpha) * k2
        k = k / (k.sum() + 1e-12)
        return k.view(1, 1, self.kh, self.kw)


parser = argparse.ArgumentParser()
parser.add_argument('--num_iter', type=int, default=4000, help='number of epochs of training')
parser.add_argument('--img_size', type=int, default=[256, 256], help='size of each image dimension')
parser.add_argument('--kernel_size', type=int, default=[31, 31], help='size of blur kernel [height, width]')
parser.add_argument('--data_path', type=str, default="datasets/fibre/", help='path to blurry image')
parser.add_argument('--data_name', type=str, default="00000000_350000.bmp", help='data_name to blurry image')
parser.add_argument('--save_path', type=str, default="results/fibre/", help='path to save results')
parser.add_argument('--new_size', type=int, default=200, help='new_size long side rescale')
parser.add_argument('--save_frequency', type=int, default=100, help='lfrequency to save results')

# physics + fusion controls
parser.add_argument('--mu_phys', type=float, default=2, help='weight for physics consistency ||k_free - k_phys||^2')
parser.add_argument('--beta_init', type=float, default=0.8, help='initial fusion weight for physics kernel (0..1)')
opt = parser.parse_args()

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
dtype = torch.cuda.FloatTensor

warnings.filterwarnings("ignore")

INPUT = 'noise'
pad = 'reflection'
LR = 0.001
num_iter = opt.num_iter
reg_noise_std = 0.001

save_path = opt.save_path
os.makedirs(save_path, exist_ok=True)

files_source = (glob.glob(os.path.join(opt.data_path, '*.jpg')) +
                glob.glob(os.path.join(opt.data_path, '*.png')) +
                glob.glob(os.path.join(opt.data_path, '*.jpeg')) +
                glob.glob(os.path.join(opt.data_path, '*.bmp'))
                )
print("tyf files_source", files_source)
files_source.sort()

image_observe = None
for f in files_source:
    if opt.data_name in f:
        image_observe = f

if image_observe is None:
    print(" f_blur is None")
    sys.exit(0)

imgname = os.path.basename(image_observe)
imgname = os.path.splitext(imgname)[0]
print("imgname", imgname)
print("image_observe", image_observe)
_, imgs = get_image(image_observe, resize_longest_side=opt.new_size)
y = np_to_torch(imgs).type(dtype)
print("tyf y", y.shape)

img_size = imgs.shape
print("tyf img_size", img_size)

# pad size for conv2d valid (no padding) to match DIP conventions
padh, padw = opt.kernel_size[0]-1, opt.kernel_size[1]-1
opt.img_size[0], opt.img_size[1] = img_size[1]+padh, img_size[2]+padw

# Gx: DIP image generator
input_depth = 8
net_input = get_noise(input_depth, INPUT, (opt.img_size[0], opt.img_size[1])).type(dtype)
net = skip(input_depth, 1,
           num_channels_down=[128, 128, 128, 128, 128],
           num_channels_up=[128, 128, 128, 128, 128],
           num_channels_skip=[16, 16, 16, 16, 16],
           upsample_mode='bilinear',
           need_sigmoid=True, need_bias=True, pad=pad, act_fun='LeakyReLU')
net = net.type(dtype)

# Gk_free: FCN kernel generator (kept from SelfDeblur)
n_k = 200
net_input_kernel = get_noise(n_k, INPUT, (1, 1)).type(dtype)
net_input_kernel.squeeze_()
net_kernel = fcn(n_k, opt.kernel_size[0] * opt.kernel_size[1])
net_kernel = net_kernel.type(dtype)

# Gk_phys: physics PSF
psf = PhysicsPSF(ksize_hw=(opt.kernel_size[0], opt.kernel_size[1]),
                 init_sigma1=1.6, init_delta=1.6, init_alpha=0.9)
psf = psf.type(dtype)

# # Fusion weight beta = sigmoid(beta_raw)
# beta_init = max(1e-5, min(1 - 1e-5, float(opt.beta_init)))
# beta_logit = np.log(beta_init / (1 - beta_init)).astype(np.float32)
# beta_raw = nn.Parameter(torch.tensor(beta_logit))

# Losses
tv_weight = 1e-6  # keep same as V2 by default
tv_loss = TVLoss(tv_loss_weight=tv_weight)
mse = torch.nn.MSELoss().type(dtype)

# Optimizer
optimizer = torch.optim.Adam([
    {'params': net.parameters()},
    {'params': net_kernel.parameters(), 'lr': 1e-4},
    {'params': psf.parameters(), 'lr': 1e-4},
    # {'params': [beta_raw], 'lr': 5e-3},
], lr=LR)
scheduler = MultiStepLR(optimizer, milestones=[700, 800, 900], gamma=0.5)

# Save inputs
net_input_saved = net_input.detach().clone()
net_input_kernel_saved = net_input_kernel.detach().clone()
print("tyf net_input_saved", net_input_saved.shape)

for step in tqdm(range(num_iter)):
    # input regularization
    net_input = net_input_saved + reg_noise_std * torch.zeros(net_input_saved.shape).type_as(net_input_saved.data).normal_()

    scheduler.step(step)
    optimizer.zero_grad()

    # image and kernels
    out_x = net(net_input)
    k_free = net_kernel(net_input_kernel).view(-1, 1,
                                               opt.kernel_size[0],
                                               opt.kernel_size[1])  # fcn includes Softmax
    k_phys = psf()
    # beta = torch.sigmoid(beta_raw.to(out_x.device))
    # print("beta", beta)
    beta = 0
    k_mix = (1.0 - beta) * k_free + beta * k_phys
    k_mix = k_mix / (k_mix.sum() + 1e-12)
    # print("out_x.shape",out_x.shape)
    out_y = nn.functional.conv2d(out_x, k_mix, padding=0, bias=None)
    # print("out_y.shape", out_y.shape)
    # losses: data + TV + physics consistency
    total_loss = mse(out_y, y) + tv_loss(out_x)
    if opt.mu_phys > 0:
        total_loss = total_loss + opt.mu_phys * (k_free - k_phys).pow(2).mean()

    total_loss.backward()
    optimizer.step()

    if (step + 1) % opt.save_frequency == 0:
        # 1) save restored image (cropped back to original size)
        save_path_restore = os.path.join(save_path, f'x_{imgname}_{opt.kernel_size[0]}.png')
        out_x_np = torch_to_np(out_x).squeeze()
        out_x_np = out_x_np[padh//2:padh//2+img_size[1], padw//2:padw//2+img_size[2]]
        out_x_np = (out_x_np - out_x_np.min()) / (out_x_np.max() - out_x_np.min() + 1e-12)
        imsave(save_path_restore, (out_x_np * 255).astype(np.uint8))

        # 2) side-by-side origin and restored
        imgs_save = imgs[0]
        imgs_save = (imgs_save - imgs_save.min()) / (imgs_save.max() - imgs_save.min() + 1e-12)
        imgs_8 = (imgs_save * 255).astype(np.uint8)
        out_8 = (out_x_np * 255).astype(np.uint8)
        if imgs_8.shape[0] != out_8.shape[0]:
            raise ValueError("两张图片的高度不一致，无法水平拼接。")
        gap = np.ones((imgs_8.shape[0], 10), dtype=np.uint8) * 255
        combined = np.hstack((imgs_8, gap, out_8))
        Image.fromarray(combined).save(os.path.join(save_path, f'c_{imgname}_{opt.kernel_size[0]}.png'))

        # 3) save kernels (mix, free, phys) upscaled for visualization
        def save_kernel(prefix, k):
            k_np = torch_to_np(k).squeeze()
            k_np = k_np / (k_np.max() + 1e-12)
            k_np = (k_np - k_np.min()) / (k_np.max() - k_np.min() + 1e-12)
            k_8 = (k_np * 255).astype(np.uint8)
            scale = max(1, 10)
            k_big = cv2.resize(k_8, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            imsave(os.path.join(save_path, f'{prefix}_{imgname}_{opt.kernel_size[0]}.png'), k_big)

        save_kernel('k', k_mix)
        save_kernel('kf', k_free)
        save_kernel('kp', k_phys)

        # # log current physics params and beta
        # s1, s2, a = psf.params()
        # with open(os.path.join(save_path, f'psf_params_{imgname}.txt'), 'a') as f:
        #     f.write(f"iter={step+1}, sigma1={float(s1.item()):.4f}, sigma2={float(s2.item()):.4f}, alpha={float(a.item()):.4f}, beta={float(beta.item()):.4f}\n")
