import argparse
import os
from typing import Tuple
import warnings

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.io import imsave
from PIL import Image

from tqdm import tqdm
from torch.optim.lr_scheduler import MultiStepLR

# Reuse utilities and S/R pieces from SR_model
import SR_model as SR

from networks.skip import skip
from networks.fcn import fcn
from utils.common_utils import get_noise, np_to_torch, torch_to_np
from loss.TVLoss import TVLoss
from utils.common_utils import *

"""
2025.12.27
V1: Designed by AI
V2: 不加 SR, 让 DIP可以正常跑， 不管是不是先压缩图像
V4:  代码基于V2, 计算先进行差值， 再进行我的DIP, 两阶段
    
"""

class PhysicsPSF(nn.Module):
    """
    Minimal physics-guided radial PSF: 2-Gaussian mixture (non-negative, normalized, rotationally symmetric).
    k(r) ∝ α·exp(-r^2/(2σ1^2)) + (1-α)·exp(-r^2/(2σ2^2)) with σ2>σ1.
    """
    def __init__(self, ksize_hw=(21, 21), init_sigma1=1.6, init_delta=1.6, init_alpha=0.9, eps=1e-6):
        super().__init__()
        self.kh, self.kw = int(ksize_hw[0]), int(ksize_hw[1])
        self.eps = eps
        yc = (self.kh - 1) / 2.0
        xc = (self.kw - 1) / 2.0
        ys = torch.arange(self.kh).float() - yc
        xs = torch.arange(self.kw).float() - xc
        yy, xx = torch.meshgrid(ys, xs, indexing='ij')
        self.register_buffer('r2', yy.pow(2) + xx.pow(2))

        def inv_softplus(v: float) -> torch.Tensor:
            v = torch.tensor(float(v))
            return torch.log(torch.expm1(v))

        def inv_sigmoid(a: float) -> torch.Tensor:
            a = max(1e-6, min(1 - 1e-6, float(a)))
            return torch.tensor(np.log(a / (1 - a)), dtype=torch.float32)

        self.sigma1_raw = nn.Parameter(inv_softplus(init_sigma1 - eps))
        self.delta_raw = nn.Parameter(inv_softplus(init_delta))
        self.alpha_raw = nn.Parameter(inv_sigmoid(init_alpha))

    def params(self):
        sigma1 = F.softplus(self.sigma1_raw) + self.eps
        sigma2 = sigma1 + F.softplus(self.delta_raw)
        alpha = torch.sigmoid(self.alpha_raw)
        return sigma1, sigma2, alpha

    def forward(self) -> torch.Tensor:
        sigma1, sigma2, alpha = self.params()
        k1 = torch.exp(-self.r2 / (2.0 * (sigma1 ** 2)))
        k2 = torch.exp(-self.r2 / (2.0 * (sigma2 ** 2)))
        k = alpha * k1 + (1.0 - alpha) * k2
        k = k / (k.sum() + 1e-12)
        return k.view(1, 1, self.kh, self.kw)


def to_uint8(x: np.ndarray) -> np.uint8:
    x = x.astype(np.float32)
    x = x - x.min()
    m = x.max()
    if m > 1e-8:
        x = x / m
    return (x * 255.0).clip(0, 255).astype(np.uint8)


def build_phi_from_g(g: np.ndarray, frac: float = 0.25) -> np.ndarray:
    P = int(g.shape[0])
    rad = (P - 1) / 2.0
    sigma = max(1.0, float(frac * rad))
    return SR._gaussian_kernel(P, sigma)


def torch_same_conv2d(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    kh, kw = k.shape[-2], k.shape[-1]
    pad_h = kh // 2
    pad_w = kw // 2
    return F.conv2d(x, k, padding=(pad_h, pad_w))


def scatter_impulse(values: torch.Tensor, points_xy: torch.Tensor, shape_hw: Tuple[int, int]) -> torch.Tensor:
    """Scatter-add a vector of values into an impulse image at given integer points.
    values: [M] float tensor, points_xy: [M,2] float (x,y), shape_hw: (H,W)
    Returns [1,1,H,W].
    """
    H, W = shape_hw
    ys = torch.clamp(points_xy[:, 1].round().long(), 0, H - 1)
    xs = torch.clamp(points_xy[:, 0].round().long(), 0, W - 1)
    idx = (ys * W + xs).view(-1)
    imp = torch.zeros(H * W, device=values.device, dtype=values.dtype)
    imp = imp.scatter_add(0, idx, values.view(-1))
    imp = imp.view(1, 1, H, W)
    return imp


def splat_interpolate(H, W, points_xy, values, sigma=2.0, eps=1e-6):
    """
    Normalized splatting interpolation.
    points_xy: (M,2) float (x,y)
    values:    (M,)  float
    sigma: Gaussian blur sigma in pixels
    returns x0: (H,W) float
    """
    imp = np.zeros((H, W), np.float32)
    den = np.zeros((H, W), np.float32)

    xs = np.clip(np.round(points_xy[:,0]).astype(np.int32), 0, W-1)
    ys = np.clip(np.round(points_xy[:,1]).astype(np.int32), 0, H-1)

    # scatter-add
    np.add.at(imp, (ys, xs), values.astype(np.float32))
    np.add.at(den, (ys, xs), 1.0)

    # blur both
    imp_b = cv2.GaussianBlur(imp, (0,0), sigmaX=sigma, sigmaY=sigma)
    den_b = cv2.GaussianBlur(den, (0,0), sigmaX=sigma, sigmaY=sigma)

    x0 = imp_b / (den_b + eps)
    return x0, den_b



def main():
    parser = argparse.ArgumentParser(description='Joint deblur + de-honeycomb (SR + DIP)')
    parser.add_argument('--data_path', type=str, default='datasets/fibre/', help='folder of input image (same as SR_model)')
    # parser.add_argument('--image', type=str,
    #                     default='Image_20251130053749926_crop_2.png',
    #                     help='image filename (same as SR_model)')
    # parser.add_argument('--image', type=str,
    #                     default='00000000_350000.bmp',
    #                     help='image filename (same as SR_model)')
    parser.add_argument('--image', type=str,
                        default='dehoneycomb.png',
                        help='image filename (same as SR_model)')
    parser.add_argument('--outdir', type=str, default='results/fibre_joint', help='output directory')
    parser.add_argument('--num_iter', type=int, default=4000)
    parser.add_argument('--kernel_size', type=int, nargs=2, default=[31, 31])
    parser.add_argument('--new_size', type=int, default=200, help='new_size long side rescale')
    parser.add_argument('--save_frequency', type=int, default=100)
    parser.add_argument('--mu_phys', type=float, default=2)
    parser.add_argument('--tv_weight', type=float, default=1e-6)


    parser.add_argument('--patch_scale', type=float, default=0.7, help='template g patch scale')
    # Detection mode and FFT params
    parser.add_argument("--detect_mode", type=str, default="fft", choices=["fft", "spatial"],
                        help="Use frequency-domain lattice detection (fft) or local-spatial peaks (spatial)")
    parser.add_argument("--fft_topk", type=int, default=12, help="Top-K FFT peaks to consider")
    parser.add_argument("--fft_minrad_frac", type=float, default=0.05, help="Min radius fraction for FFT annulus mask")
    parser.add_argument("--fft_maxrad_frac", type=float, default=0.45, help="Max radius fraction for FFT annulus mask")
    parser.add_argument("--fft_peak_sep", type=int, default=8, help="Minimum pixel separation between FFT peaks")
    parser.add_argument("--offset_steps", type=int, default=20, help="Grid search steps for lattice offset optimization")

    args = parser.parse_args()

    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.cuda.FloatTensor
    warnings.filterwarnings("ignore")
    os.makedirs(args.outdir, exist_ok=True)

    #
    #
    # # 1) Load and preprocess
    # # Match SR_model reading convention (concatenation)
    # img_gray = SR.read_gray(args.data_path + args.image)
    # hh, ww = img_gray.shape
    # print("ww, hh", ww, hh)
    # scale = args.new_size / max(ww, hh)
    # new_w = int(ww * scale)
    # new_h = int(hh * scale)
    # img_gray = cv2.resize(img_gray, (new_w, new_h))
    # cv2.imwrite(os.path.join(args.outdir, "img_gray.png"), to_uint8(img_gray))
    # y = SR.preprocess(img_gray)  # [0,1]
    # H, W = y.shape
    # print("H, W", H, W)
    # cv2.imwrite(os.path.join(args.outdir, "y.png"), to_uint8(y))
    #
    # # 2) Detect core
    # _, points_xy, pitch, angle, debug = SR.detect_points_xy(args, img_gray)
    # # Save detection overlays
    # overlay_pts = SR._draw_points(img_gray, points_xy, color=(0, 0, 255), r=4)
    # cv2.imwrite(os.path.join(args.outdir, "points_overlay.png"), overlay_pts)
    # canvas_pts = SR.draw_points_on_blank((H, W), points_xy, radius=4, bg_value=255, color=(0, 0, 255))
    # cv2.imwrite(os.path.join(args.outdir, "points_canvas.png"), canvas_pts)
    #
    # # 3) Estimate g with robust fallback
    # tmpl = SR.estimate_g_template(img_gray, points_xy, pitch=pitch, patch_scale=args.patch_scale,
    #                               use_median=True, enforce_radial=True, max_patches=4000)
    # g_np = tmpl.g.astype(np.float32)
    # cv2.imwrite(os.path.join(args.outdir, 'g.png'), to_uint8(g_np))
    # phi_np = build_phi_from_g(g_np, frac=0.25)

    """
    ##################################################################
    DIP
    """
    # Get y_t
    _, imgs = get_image(args.data_path + args.image, resize_longest_side=args.new_size)
    # _, imgs = get_image(args.data_path + args.image)
    y_t = np_to_torch(imgs).type(dtype)
    img_size = imgs.shape
    print("tyf img_size", img_size)


    # DIP image generator
    input_depth = 8
    H, W = img_size[1], img_size[2]
    padh, padw = args.kernel_size[0] - 1, args.kernel_size[1] - 1
    net_input = get_noise(input_depth, 'noise', (H+padh, W+padw)).type(dtype)
    net = skip(input_depth, 1,
               num_channels_down=[128, 128, 128, 128, 128],
               num_channels_up=[128, 128, 128, 128, 128],
               num_channels_skip=[16, 16, 16, 16, 16],
               upsample_mode='bilinear',
               need_sigmoid=True, need_bias=True, pad='reflection', act_fun='LeakyReLU').to(device)
    net = net.type(dtype)

    # Kernel generators: free (FCN) + physics (2-Gaussian)
    # Gk_free: FCN kernel generator (kept from SelfDeblur)
    n_k = 200
    net_input_kernel = get_noise(n_k, 'noise', (1, 1)).type(dtype)
    net_input_kernel.squeeze_()
    net_kernel = fcn(n_k, args.kernel_size[0] * args.kernel_size[1])
    net_kernel = net_kernel.type(dtype)
    # Gk_phys: physics PSF
    psf = PhysicsPSF(ksize_hw=(args.kernel_size[0], args.kernel_size[1]),
                     init_sigma1=1.6, init_delta=1.6, init_alpha=0.9)
    psf = psf.type(dtype)

    # Scale and bias for rendering
    # s_raw = nn.Parameter(torch.tensor(1.0))
    # o_bias = nn.Parameter(torch.tensor(0.0))

    # Losses
    tv_loss = TVLoss(tv_loss_weight=args.tv_weight)
    mse = nn.MSELoss().type(dtype)

    # Optimizer
    optimizer = torch.optim.Adam([
        {'params': net.parameters()},
        {'params': net_kernel.parameters(), 'lr': 1e-4},
        {'params': psf.parameters(), 'lr': 1e-4},
        # {'params': [s_raw, o_bias], 'lr': 5e-3},
    ], lr=0.001)
    scheduler = MultiStepLR(optimizer, milestones=[700, 800, 900], gamma=0.5)

    reg_noise_std = 0.001
    net_input_saved = net_input.detach().clone()
    print("tyf net_input_saved", net_input_saved.shape)
    # net_input_kernel_saved = net_input_kernel.detach().clone()
    # print("tyf net_input_kernel_saved", net_input_kernel_saved.shape)

    for step in tqdm(range(args.num_iter)):
        # input regularization
        net_input = net_input_saved + reg_noise_std * torch.zeros(net_input_saved.shape).type_as(
            net_input_saved.data).normal_()
        scheduler.step(step)
        optimizer.zero_grad()

        out_x = net(net_input)
        k_free = net_kernel(net_input_kernel).view(-1, 1,
                                                   args.kernel_size[0],
                                                   args.kernel_size[1])  # fcn includes Softmax
        k_phys = psf()
        k_free = k_free / (k_free.sum() + 1e-12)
        out_y = nn.functional.conv2d(out_x, k_free, padding=0, bias=None)
        total_loss = mse(out_y, y_t) + tv_loss(out_x)
        if args.mu_phys > 0:
            total_loss = total_loss + args.mu_phys * (k_free - k_phys).pow(2).mean()

        total_loss.backward()
        optimizer.step()



        # # sampling S: convolve with phi then index at points
        # b_phi = torch_same_conv2d(b, phi_t)  # [1,1,H,W]
        # cv2.imwrite(os.path.join(args.outdir, "b_phi.png"), to_uint8(torch_to_np(b_phi).squeeze()))
        # ys = torch.clamp(pts_t[:, 1].round().long(), 0, H - 1)
        # xs = torch.clamp(pts_t[:, 0].round().long(), 0, W - 1)
        # c = b_phi[0, 0, ys, xs].contiguous()  # [M]
        #
        # # rendering R: scatter amplitudes then convolve with g
        # imp = scatter_impulse(c, pts_t, (H, W))  # [1,1,H,W]
        # y_hat = torch_same_conv2d(imp, g_t)
        #
        # # affine fit
        # s = F.softplus(s_raw)
        # y_fit = s * y_hat + o_bias



        # just for save
        if (step + 1) % args.save_frequency == 0 or step + 1 == args.num_iter:

            # y_hat_np = y_hat.detach().cpu().numpy()[0, 0]
            # cv2.imwrite(os.path.join(args.outdir,
            #                          f'y_hat_{args.kernel_size[0]}.png'),
            #             to_uint8(y_hat_np))
            #
            # y_fit_np = y_fit.detach().cpu().numpy()[0, 0]
            # cv2.imwrite(os.path.join(args.outdir,
            #                          f'y_fit_{args.kernel_size[0]}.png'),
            #             to_uint8(y_fit_np))

            # x_np = out_x.detach().clamp(0, 1).cpu().numpy()[0, 0]
            # k_np = k.detach().cpu().numpy()[0, 0]
            # cv2.imwrite(os.path.join(args.outdir, f'x_{1:05d}.png'), to_uint8(x_np))
            # # upscale kernel for viz
            # k_v = to_uint8(k_np / (k_np.max() + 1e-12))
            # k_big = cv2.resize(k_v, (0, 0), fx=10, fy=10, interpolation=cv2.INTER_NEAREST)
            # cv2.imwrite(os.path.join(args.outdir, f'k_{1:05d}.png'), k_big)

            # 1) save image x (cropped back to original size)
            out_x_np = torch_to_np(out_x).squeeze()
            out_x_np = out_x_np[padh//2:padh//2+H, padw//2:padw//2+W]
            out_x_np = (out_x_np - out_x_np.min()) / (out_x_np.max() - out_x_np.min() + 1e-12)
            imsave(os.path.join(args.outdir, f'x_{args.kernel_size[0]}.png'),
                   (out_x_np * 255).astype(np.uint8))

            # 2) side-by-side origin and restored
            imgs_save = imgs[0]
            imgs_save = (imgs_save - imgs_save.min()) / (imgs_save.max() - imgs_save.min() + 1e-12)
            imgs_8 = (imgs_save * 255).astype(np.uint8)
            out_8 = (out_x_np * 255).astype(np.uint8)
            if imgs_8.shape[0] != out_8.shape[0]:
                raise ValueError("两张图片的高度不一致，无法水平拼接。")
            gap = np.ones((imgs_8.shape[0], 10), dtype=np.uint8) * 255
            combined = np.hstack((imgs_8, gap, out_8))
            Image.fromarray(combined).save(os.path.join(args.outdir,
                                                        f'compare_{args.kernel_size[0]}.png'))

            # 3) save kernels (mix, free, phys) upscaled for visualization
            k_np = torch_to_np(k_free).squeeze()
            k_np = k_np / (k_np.max() + 1e-12)
            k_np = (k_np - k_np.min()) / (k_np.max() - k_np.min() + 1e-12)
            k_8 = (k_np * 255).astype(np.uint8)
            scale = max(1, 10)
            k_big = cv2.resize(k_8, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            imsave(os.path.join(args.outdir,
                                f'k_{args.kernel_size[0]}.png'), k_big)

    print(f'Done. Results saved to {args.outdir}')


if __name__ == '__main__':
    main()
