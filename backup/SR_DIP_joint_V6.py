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
from typing import Tuple, Dict, Any

from tqdm import tqdm
from torch.optim.lr_scheduler import MultiStepLR

# Reuse utilities and S/R pieces from SR_model
import SR_model as SR
from dehoneycomb import dehoneycomb_fft

from networks.skip import skip
from networks.fcn import fcn
from utils.common_utils import get_noise, np_to_torch, torch_to_np
from loss.TVLoss import TVLoss
from utils.common_utils import *

"""
2025.12.27
V1: Designed by AI
V2: 不加 SR, 让 DIP可以正常跑， 不管是不是先压缩图像。 
V3: DIP+SR 效果不好！ 但是代码先保留, 我要加入新的可学习选项
V6: 
    尝试了，将图像resize之后再进行，效果不好，整体会有细节缺失
    
"""


def charbonnier(x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    # robust L1-like loss
    return torch.sqrt(x * x + eps * eps)

def point_sample_bilinear(img_1chw: torch.Tensor, pts_xy: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """
    img_1chw: [1,1,H,W]
    pts_xy:   [M,2] in pixel coords (x,y), float
    return:   [M] bilinear sampled values
    """
    gx = (pts_xy[:, 0] / (W - 1)) * 2 - 1
    gy = (pts_xy[:, 1] / (H - 1)) * 2 - 1
    grid = torch.stack([gx, gy], dim=1).view(1, -1, 1, 2)  # [1,M,1,2]
    samp = F.grid_sample(img_1chw, grid, mode='bilinear',
                         padding_mode='border', align_corners=True)
    return samp[0, 0, :, 0]  # [M]

def build_core_mask_from_points(points_xy: torch.Tensor,
                                g_1chw: torch.Tensor,
                                shape_hw: tuple,
                                thr: float = 0.25) -> torch.Tensor:
    """
    生成一个 core 覆盖 mask：在 points 上散射 1，然后与 g 做 same-conv，再阈值。
    返回 mask: [1,1,H,W] float {0,1}
    """
    H, W = shape_hw
    device = points_xy.device
    ones = torch.ones(points_xy.shape[0], device=device, dtype=torch.float32)

    # scatter impulses
    ys = torch.clamp(points_xy[:, 1].round().long(), 0, H - 1)
    xs = torch.clamp(points_xy[:, 0].round().long(), 0, W - 1)
    idx = (ys * W + xs).view(-1)

    imp = torch.zeros(H * W, device=device, dtype=torch.float32)
    imp = imp.scatter_add(0, idx, ones)
    imp = imp.view(1, 1, H, W)

    # same conv with g (note: conv2d is correlation; if g is radial it's fine)
    kh, kw = g_1chw.shape[-2], g_1chw.shape[-1]
    pad = (kh // 2, kw // 2)
    cov = F.conv2d(imp, g_1chw, padding=pad)  # [1,1,H,W]

    # normalize cov to [0,1] for stable threshold
    cov = cov / (cov.max() + 1e-8)
    mask = (cov >= thr).float()
    return mask

def kernel_min_moment_penalty(k_1chw: torch.Tensor, min_m2: float = 8.0) -> torch.Tensor:
    """
    防止 kernel 塌缩：约束二阶矩 >= min_m2。
    k_1chw: [1,1,kh,kw]，假设已归一化 sum=1
    min_m2: 最小二阶矩阈值（像素^2），你可根据 kernel_size 调
    """
    kh, kw = k_1chw.shape[-2], k_1chw.shape[-1]
    device = k_1chw.device
    yc = (kh - 1) / 2.0
    xc = (kw - 1) / 2.0
    ys = torch.arange(kh, device=device).float() - yc
    xs = torch.arange(kw, device=device).float() - xc
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    r2 = yy * yy + xx * xx
    m2 = (k_1chw[0, 0] * r2).sum()
    return F.relu(min_m2 - m2) ** 2

def grad(img):
    gx = img[:,:,:,1:] - img[:,:,:,:-1]
    gy = img[:,:,1:,:] - img[:,:,:-1,:]
    return gx, gy

def sobel_grad(img_1chw: torch.Tensor):
    # img_1chw: [1,1,H,W]
    device = img_1chw.device
    kx = torch.tensor([[-1, 0, 1],
                       [-2, 0, 2],
                       [-1, 0, 1]], device=device, dtype=img_1chw.dtype).view(1,1,3,3)
    ky = torch.tensor([[-1,-2,-1],
                       [ 0, 0, 0],
                       [ 1, 2, 1]], device=device, dtype=img_1chw.dtype).view(1,1,3,3)
    gx = F.conv2d(img_1chw, kx, padding=1)
    gy = F.conv2d(img_1chw, ky, padding=1)
    return gx, gy

def lowfreq_grad_loss(y_fit: torch.Tensor,
                      y_t: torch.Tensor,
                      mask_t: torch.Tensor | None,
                      ds: int = 8,
                      w: float = 0.03):
    """
    ds: downsample factor. 6~12 都行。越大越不看蜂窝。
    """
    # 1) downsample (anti-aliasing)
    y1 = F.avg_pool2d(y_fit, kernel_size=ds, stride=ds)
    y2 = F.avg_pool2d(y_t,   kernel_size=ds, stride=ds)

    if mask_t is not None:
        m  = F.avg_pool2d(mask_t, kernel_size=ds, stride=ds)
        m  = (m > 0.5).to(y1.dtype)

    # 2) sobel gradients
    gx1, gy1 = sobel_grad(y1)
    gx2, gy2 = sobel_grad(y2)

    # 3) robust loss (Charbonnier)
    lx = charbonnier(gx1 - gx2).mean()
    ly = charbonnier(gy1 - gy2).mean()

    if mask_t is not None:
        lx = (charbonnier(gx1 - gx2) * m).sum() / (m.sum() + 1e-8)
        ly = (charbonnier(gy1 - gy2) * m).sum() / (m.sum() + 1e-8)

    return w * (lx + ly)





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


def apply_fft_mask_torch(y_1chw: torch.Tensor, mask_hw: torch.Tensor) -> torch.Tensor:
    """
    Apply a fixed spectral mask (from dehoneycomb.py idea) to a 1CHW image.
    y_1chw: [1,1,H,W], mask_hw: [H,W] in shifted FFT domain.
    """
    y = y_1chw[0, 0]
    F = torch.fft.fft2(y)
    F = torch.fft.fftshift(F)
    F = F * mask_hw
    y_f = torch.fft.ifft2(torch.fft.ifftshift(F))
    return y_f.real[None, None]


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

def splat_bilinear(values: torch.Tensor, points_xy: torch.Tensor, shape_hw):
    """
    values: [M], points_xy: [M,2] (x,y) float
    return: [1,1,H,W] differentiable wrt points_xy (almost everywhere)
    """
    H, W = shape_hw
    x = points_xy[:, 0].clamp(0, W - 1 - 1e-6)
    y = points_xy[:, 1].clamp(0, H - 1 - 1e-6)

    x0 = torch.floor(x)
    y0 = torch.floor(y)
    x1 = x0 + 1
    y1 = y0 + 1

    x0l = x0.long(); y0l = y0.long()
    x1l = x1.long().clamp(max=W-1)
    y1l = y1.long().clamp(max=H-1)

    wx = x - x0
    wy = y - y0

    w00 = (1-wx) * (1-wy)
    w10 = wx * (1-wy)
    w01 = (1-wx) * wy
    w11 = wx * wy

    imp = torch.zeros((H, W), device=values.device, dtype=values.dtype)

    def add_at(ix, iy, w):
        idx = (iy * W + ix).view(-1)
        imp_flat = imp.view(-1)
        imp_flat.scatter_add_(0, idx, values * w)
        return

    add_at(x0l, y0l, w00)
    add_at(x1l, y0l, w10)
    add_at(x0l, y1l, w01)
    add_at(x1l, y1l, w11)

    return imp.view(1,1,H,W)


def resize_gray_long_side(img_gray: np.ndarray, new_size: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    等比缩放灰度图，让长边 == new_size。不裁剪，不丢视野信息。
    返回: (img_resized, meta)
      meta 里包含 scale, old_hw, new_hw 方便同步缩放点/参数
    """
    if img_gray.ndim != 2:
        raise ValueError(f"img_gray must be HxW grayscale, got shape={img_gray.shape}")

    H, W = img_gray.shape
    long_side = max(H, W)
    if long_side == 0:
        raise ValueError("Empty image.")

    scale = float(new_size) / float(long_side)

    # 如果已经是目标尺寸，直接返回
    if abs(scale - 1.0) < 1e-12:
        meta = {"scale": 1.0, "old_hw": (H, W), "new_hw": (H, W)}
        return img_gray.copy(), meta

    new_H = int(round(H * scale))
    new_W = int(round(W * scale))

    # 防止出现 0 尺寸
    new_H = max(1, new_H)
    new_W = max(1, new_W)

    # 缩小用 AREA 最稳，放大用 LINEAR/CUBIC
    if scale < 1.0:
        interp = cv2.INTER_AREA
    else:
        interp = cv2.INTER_CUBIC  # 或 cv2.INTER_LINEAR

    img_rs = cv2.resize(img_gray, (new_W, new_H), interpolation=interp)

    meta = {"scale": scale, "old_hw": (H, W), "new_hw": (new_H, new_W)}
    return img_rs, meta


def scale_points_pitch_angle(points_xy: np.ndarray,
                             pitch: float,
                             angle: float,
                             scale: float) -> Tuple[np.ndarray, float, float]:
    """
    同步缩放检测结果：
      - points_xy: (x,y) 坐标乘 scale
      - pitch: 像素尺度乘 scale
      - angle: 角度不随等比缩放变化，原样返回

    points_xy: [N,2]  (x,y)
    """
    if points_xy.ndim != 2 or points_xy.shape[1] != 2:
        raise ValueError(f"points_xy must be Nx2, got shape={points_xy.shape}")

    pts = points_xy.astype(np.float32).copy()
    pts[:, 0] *= float(scale)
    pts[:, 1] *= float(scale)

    pitch_s = float(pitch) * float(scale)
    angle_s = float(angle)  # 等比缩放不改变方向角

    return pts, pitch_s, angle_s

def resize_dh_mask_to_hw_torch(dh_mask_t: torch.Tensor, new_hw: Tuple[int,int]) -> torch.Tensor:
    new_H, new_W = new_hw
    if dh_mask_t.ndim == 2:
        x = dh_mask_t[None, None]
        squeeze_back = True
    elif dh_mask_t.ndim == 4:
        x = dh_mask_t
        squeeze_back = False
    else:
        raise ValueError(f"dh_mask_t must be [H,W] or [1,1,H,W], got {tuple(dh_mask_t.shape)}")

    x_rs = F.interpolate(x, size=(new_H, new_W), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
    return x_rs[0,0] if squeeze_back else x_rs



def main():
    parser = argparse.ArgumentParser(description='Joint deblur + de-honeycomb (SR + DIP)')
    parser.add_argument('--data_path', type=str, default='datasets/fibre/', help='folder of input image (same as SR_model)')

    parser.add_argument('--image', type=str,
                        default='Image_20251130054400511_crop_1.png',
                        help='image filename (same as SR_model)')

    # parser.add_argument('--image', type=str,
    #                     default='00000000_350000.bmp',
    #                     help='image filename (same as SR_model)')

    parser.add_argument('--outdir', type=str, default='results/fibre_joint', help='output directory')
    parser.add_argument('--num_iter', type=int, default=1000)
    parser.add_argument('--kernel_size', type=int, nargs=2, default=[21, 21])
    parser.add_argument('--new_size', type=int, default=500, help='new_size long side rescale')
    parser.add_argument('--save_frequency', type=int, default=100)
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

    """
    读取 原始 y 
    """
    _, imgs = get_image(args.data_path + args.image)
    img_size = imgs.shape
    Hl, Wl = img_size[1], img_size[2]
    print("tyf img_size", img_size)
    img_gray = imgs[0]



    # Detect core
    _, points_xy, pitch, angle, _ = SR.detect_points_xy(args, img_gray)
    # Save detection overlays
    overlay_pts = SR._draw_points(img_gray, points_xy, color=(0, 0, 255), r=1)
    cv2.imwrite(os.path.join(args.outdir, "points_overlay.png"), overlay_pts)
    canvas_pts = SR.draw_points_on_blank((Hl, Wl), points_xy, radius=4, bg_value=255, color=(0, 0, 255))
    cv2.imwrite(os.path.join(args.outdir, "points_canvas.png"), canvas_pts)

    """
    整体缩放
    """
    # Resize image to long side = args.new_size
    img_small, meta = resize_gray_long_side(img_gray, args.new_size)
    print("img_small", img_small.shape)
    img_small_c = img_small[None, ...] if img_small.ndim == 2 else img_small
    y_t = np_to_torch(img_small_c).type(dtype)
    cv2.imwrite(os.path.join(args.outdir, "img_small.png"), to_uint8(img_small))

    # Scale points/pitch/angle to match resized image
    scale = meta["scale"]
    points_xy_s, pitch_s, angle_s = scale_points_pitch_angle(points_xy, pitch, angle, scale)

    # now use img_small + points_xy_s + pitch_s (+ angle_s) downstream
    H, W = img_small.shape
    overlay_pts_s = SR._draw_points(img_small, points_xy_s, color=(0, 0, 255), r=1)
    cv2.imwrite(os.path.join(args.outdir, "points_overlay_resized.png"), overlay_pts_s)

    # 全图fft去蜂窝
    _, _, dh_mask_np = dehoneycomb_fft(
        img_gray,
        rmin_frac=0.05,
        rmax_frac=0.45,
        fc_scale=0.4,
        mask_sigma=10.0,
        baseline_sigma=15.0,
    )
    dh_mask_tl = torch.from_numpy(dh_mask_np).to(device=device, dtype=torch.float32)
    # dh_mask_tl 同步缩放到同样的 H,W（推荐这个）
    dh_mask_t = resize_dh_mask_to_hw_torch(dh_mask_tl, meta["new_hw"])

    """
    Estimate g with robust fallback
    """
    tmpl = SR.estimate_g_template(img_small, points_xy_s, pitch=pitch_s, patch_scale=args.patch_scale,
                                  use_median=True, enforce_radial=True, max_patches=4000)
    g_np = tmpl.g.astype(np.float32)
    cv2.imwrite(os.path.join(args.outdir, 'g.png'), to_uint8(g_np))
    phi_np = build_phi_from_g(g_np, frac=0.25)
    cv2.imwrite(os.path.join(args.outdir, "phi_np.png"), to_uint8(phi_np))

    g_t = torch.from_numpy(g_np).to(device=device, dtype=torch.float32)[None, None, :, :]
    phi_t = torch.from_numpy(phi_np).to(device=device, dtype=torch.float32)[None, None, :, :]
    pts_t = torch.from_numpy(points_xy_s).to(device=device, dtype=torch.float32)
    # sys.exit(0)


    """
    # DIP image generator
    """
    input_depth = 8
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
    s_raw = nn.Parameter(torch.tensor(1.0))
    o_bias = nn.Parameter(torch.tensor(0.0))

    # Losses
    tv_loss = TVLoss(tv_loss_weight=args.tv_weight)
    mse = nn.MSELoss().type(dtype)

    # Optimizer
    optimizer = torch.optim.Adam([
        {'params': net.parameters()},
        {'params': net_kernel.parameters(), 'lr': 1e-4},
        {'params': psf.parameters(), 'lr': 1e-4},
        {'params': [s_raw, o_bias], 'lr': 5e-3},
    ], lr=0.001)
    scheduler = MultiStepLR(optimizer, milestones=[700, 800, 900], gamma=0.5)

    reg_noise_std = 0.001
    net_input_saved = net_input.detach().clone()
    print("tyf net_input_saved", net_input_saved.shape)
    # net_input_kernel_saved = net_input_kernel.detach().clone()
    # print("tyf net_input_kernel_saved", net_input_kernel_saved.shape)


    # --- SR: precompute c_obs and mask (only from measured y) ---
    # 1) 让 phi 作用在 y 上，再在 core 点取样，得到 c_obs
    y_phi = torch_same_conv2d(y_t, phi_t)  # [1,1,H,W]
    y_phi_np = y_phi.detach().cpu().numpy()[0, 0]  # [H,W]
    cv2.imwrite(
        os.path.join(args.outdir, "y_phi.png"),
        to_uint8(y_phi_np)
    )
    c_obs = point_sample_bilinear(y_phi, pts_t, H, W).detach()  # [M] 不参与梯度
    print("pts_t", len(pts_t), pts_t)
    print("c_obs", len(c_obs), c_obs)

    # 2) core mask：只在 core 区域做像素域约束（强烈建议）
    mask_t = build_core_mask_from_points(pts_t, g_t, (H, W), thr=0.3).detach()  # [1,1,H,W]
    # mask_t_np = mask_t.detach().cpu().numpy()[0, 0]  # [H,W]
    # cv2.imwrite(
    #     os.path.join(args.outdir, "mask_t_np.png"),
    #     to_uint8(mask_t_np)
    # )

    for step in tqdm(range(args.num_iter)):
        # input regularization
        net_input = net_input_saved + reg_noise_std * torch.zeros(net_input_saved.shape).type_as(
            net_input_saved.data).normal_()
        # net_input_np = net_input.detach().cpu().numpy()[0, 0]  # [H,W]
        # cv2.imwrite(
        #     os.path.join(args.outdir, "net_input_np.png"),
        #     to_uint8(net_input_np)
        # )
        scheduler.step(step)
        optimizer.zero_grad()

        out_x = net(net_input)
        k_free = net_kernel(net_input_kernel).view(-1, 1,
                                                   args.kernel_size[0],
                                                   args.kernel_size[1])  # fcn includes Softmax
        k_phys = psf()
        k_free = k_free / (k_free.sum() + 1e-12)
        out_y = nn.functional.conv2d(out_x, k_free, padding=0, bias=None)

        # b_phi = out_y
        b_phi = torch_same_conv2d(out_y, phi_t)  # [1,1,H,W]

        sigma = 0  # px, try 0.25~0.6
        pts_use = pts_t + sigma * torch.randn_like(pts_t)

        # S: convolve with phi then index at points
        cv2.imwrite(os.path.join(args.outdir, "b_phi.png"), to_uint8(torch_to_np(b_phi).squeeze()))
        c_pred = point_sample_bilinear(b_phi, pts_use, H, W)  # [M]
        # print("c_pred", c_pred)

        # R: scatter impulses then convolve with g
        # imp = scatter_impulse(c_pred, pts_use, (H, W))  # [1,1,H,W]
        imp = splat_bilinear(c_pred, pts_use, (H, W))
        y_hat = torch_same_conv2d(imp, g_t)  # [1,1,H,W]
        cv2.imwrite(os.path.join(args.outdir, "y_hat.png"), to_uint8(torch_to_np(y_hat).squeeze()))

        # affine (IMPORTANT: allow signed scale)
        s = s_raw  # allow s < 0 (关键)
        y_fit = s * y_hat + o_bias
        cv2.imwrite(os.path.join(args.outdir, "y_fit.png"), to_uint8(torch_to_np(y_fit).squeeze()))


        # --- Loss design (SR-centric, stable) ---
        # A) sampling-domain loss: match core measurements
        #    主项：对齐 c_pred 与 c_obs，不被 cladding 拖死
        # loss_c = charbonnier(c_pred - c_obs).mean()
        def robust_norm(v):
            med = v.median()
            mad = (v - med).abs().median() + 1e-6
            return (v - med) / mad
        loss_c = charbonnier(robust_norm(c_pred) - robust_norm(c_obs)).mean()

        # B) pixel-domain loss ONLY on core mask (weak)
        #   只在 core 区域约束 y_fit ≈ y
        diff = y_fit - y_t # 先小，后期可增大到 0.1~0.2
        loss_pix = (charbonnier(diff) * mask_t).sum() / (mask_t.sum() + 1e-8)

        # def masked_norm(x, mask, eps=1e-6):
        #     m = mask
        #     mu = (x * m).sum() / (m.sum() + eps)
        #     var = ((x - mu) ** 2 * m).sum() / (m.sum() + eps)
        #     std = torch.sqrt(var + eps)
        #     return (x - mu) / (std + eps)
        #
        # y_fit_n = masked_norm(y_fit, mask_t)
        # y_t_n = masked_norm(y_t, mask_t)
        # loss_pix = (charbonnier(y_fit_n - y_t_n) * mask_t).sum() / (mask_t.sum() + 1e-8)


        # C) TV on cropped x (avoid padding influence)
        x_crop = out_x[:, :, padh // 2:padh // 2 + H, padw // 2:padw // 2 + W]
        loss_tv = tv_loss(x_crop)

        # D) kernel regularization to prevent collapse / trivial kernel
        # (optional but highly recommended)
        loss_k_m2 = kernel_min_moment_penalty(k_free, min_m2=8.0)  # 8.0 可调：越大越“防尖核”

        # E) k_phys_loss
        k_phys_loss = (k_free - k_phys).pow(2).mean()

        # F) gradient loss
        loss_grad = lowfreq_grad_loss(y_fit, y_t, mask_t=mask_t, ds=8, w=0.03)

        # G) dehoneycomb-domain loss (spectral mask, same as dehoneycomb.py idea)
        y_fit_dh = apply_fft_mask_torch(y_fit, dh_mask_t)
        y_t_dh = apply_fft_mask_torch(y_t, dh_mask_t)
        loss_dh = charbonnier(y_fit_dh - y_t_dh).mean()
        #
        # def save_vis(path, x):
        #     x = x.detach().cpu().float().squeeze()
        #     lo = torch.quantile(x, 0.01)
        #     hi = torch.quantile(x, 0.99)
        #     x = (x - lo) / (hi - lo + 1e-8)
        #     x = x.clamp(0, 1)
        #     img8 = (x.numpy() * 255).astype("uint8")
        #     cv2.imwrite(path, img8)
        # def lowpass(x, k=9):
        #     # x: [1,1,H,W]
        #     return F.avg_pool2d(x, kernel_size=k, stride=1, padding=k // 2)
        # y_fit_dh = apply_fft_mask_torch(y_fit, dh_mask_t)
        # y_t_dh = apply_fft_mask_torch(y_t, dh_mask_t)
        # loss_dh = 0
        # for k in [3, 5, 9, 15]:
        #     loss_dh += charbonnier(lowpass(y_fit_dh, k) - lowpass(y_t_dh, k)).mean()
        # loss_dh /= 3

        # y_fit_dh_3 = lowpass(y_t_dh, k=3)
        # y_fit_dh_9 = lowpass(y_t_dh, k=9)
        # y_fit_dh_15 = lowpass(y_t_dh, k=15)
        # save_vis(os.path.join(args.outdir, "y_fit_dh_3.png"), y_fit_dh_3)
        # save_vis(os.path.join(args.outdir, "y_fit_dh_9.png"), y_fit_dh_9)
        # save_vis(os.path.join(args.outdir, "y_fit_dh_15.png"), y_fit_dh_15)

        cv2.imwrite(os.path.join(args.outdir, "y_fit_dh.png"), to_uint8(torch_to_np(y_fit_dh).squeeze()))
        cv2.imwrite(os.path.join(args.outdir, "y_t_dh.png"), to_uint8(torch_to_np(y_t_dh).squeeze()))

        # total loss
        total_loss = (0.01 * loss_c + 1 * loss_pix + 0.0 * loss_dh
                      + 1.0 * loss_tv + 0.0 * loss_k_m2 +
                      0.0 * k_phys_loss + 0.0 * loss_grad)
        total_loss.backward()
        optimizer.step()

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
            print("out_x_np", np.max(out_x_np), np.min(out_x_np))
            # out_x_np = np.clip(out_x_np, 0, 1)
            # out_x_np = (out_x_np - out_x_np.min()) / (out_x_np.max() - out_x_np.min() + 1e-12)
            imsave(os.path.join(args.outdir, f'x_{args.kernel_size[0]}.png'),
                   (out_x_np * 255).astype(np.uint8))

            # 2) side-by-side origin and restored
            imgs_8 = (img_small * 255).astype(np.uint8)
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
