import argparse
import os
import sys
from typing import Tuple
import warnings
import random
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

V7： 想要让整张图裁切，参数共享， 裁剪的不是“换一张噪声”，而是从同一张固定噪声图里取不同的局部patch。
    效果不好， 实在不好调节。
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

def robust_norm(v):
    med = v.median()
    mad = (v - med).abs().median() + 1e-6
    return (v - med) / mad


def sample_crop_with_context(H, W, center_hw=(384, 384), context=64):
    """返回 center ROI + 带context的 input ROI
    center: (y0, x0, hc, wc)
    input : (top, left, hin, win) 其中 hin>=hc, win>=wc
    """
    hc, wc = center_hw
    y0 = random.randint(0, max(0, H - hc))
    x0 = random.randint(0, max(0, W - wc))

    top  = max(0, y0 - context)
    left = max(0, x0 - context)
    bot  = min(H, y0 + hc + context)
    rig  = min(W, x0 + wc + context)

    hin = bot - top
    win = rig - left
    return (y0, x0, hc, wc), (top, left, hin, win)

def select_points_in_rect(pts_xy: torch.Tensor, top: int, left: int, hin: int, win: int):
    """筛选落在 [left,left+win) x [top,top+hin) 的点，返回mask与局部坐标"""
    x = pts_xy[:, 0]
    y = pts_xy[:, 1]
    m = (x >= left) & (x < left + win) & (y >= top) & (y < top + hin)
    pts_loc = pts_xy[m].clone()
    pts_loc[:, 0] -= left
    pts_loc[:, 1] -= top
    return m, pts_loc

def select_points_in_center(pts_loc: torch.Tensor, cy: int, cx: int, hc: int, wc: int):
    """只用中心ROI内的点去算loss_c（避免边界引入不一致）"""
    x = pts_loc[:, 0]
    y = pts_loc[:, 1]
    m = (x >= cx) & (x < cx + wc) & (y >= cy) & (y < cy + hc)
    return m

def hann2d(h, w, device, dtype):
    wy = torch.hann_window(h, periodic=False, device=device, dtype=dtype)
    wx = torch.hann_window(w, periodic=False, device=device, dtype=dtype)
    return (wy[:, None] * wx[None, :]).clamp_min(1e-6)

@torch.no_grad()
def stitch_x_from_tiles(net, net_input_cpu, H, W, padh, padw,
                        tile_hw=(384,384), context=64, device='cuda', dtype=torch.float32):
    """推理阶段：同一个网络，按tile重建 x，重叠区域用Hann融合，避免拼接缝"""
    hc, wc = tile_hw
    out_acc = torch.zeros((H, W), device=device, dtype=dtype)
    w_acc   = torch.zeros((H, W), device=device, dtype=dtype)

    stride_y = max(32, hc - 2*context)
    stride_x = max(32, wc - 2*context)

    for y0 in range(0, H, stride_y):
        for x0 in range(0, W, stride_x):
            y0 = min(y0, H - hc)
            x0 = min(x0, W - wc)

            top  = max(0, y0 - context)
            left = max(0, x0 - context)
            bot  = min(H, y0 + hc + context)
            rig  = min(W, x0 + wc + context)
            hin, win = bot-top, rig-left

            net_in = net_input_cpu[:, :, top:top+hin+padh, left:left+win+padw].to(device=device, dtype=dtype)
            out_x  = net(net_in)  # [1,1,hin+padh, win+padw]

            # crop回 hin,win 对齐原图
            x_crop = out_x[:, :, padh//2:padh//2+hin, padw//2:padw//2+win][0,0]

            # 只取中心hc,wc，并Hann融合
            cy, cx = y0 - top, x0 - left
            x_c = x_crop[cy:cy+hc, cx:cx+wc]
            w2 = hann2d(hc, wc, device=device, dtype=dtype)

            out_acc[y0:y0+hc, x0:x0+wc] += x_c * w2
            w_acc[y0:y0+hc, x0:x0+wc]   += w2

    x_full = out_acc / (w_acc + 1e-8)
    return x_full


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
    parser.add_argument('--num_iter', type=int, default=4000)
    parser.add_argument('--kernel_size', type=int, nargs=2, default=[31, 31])
    parser.add_argument('--new_size', type=int, default=200, help='new_size long side rescale')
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
    Get 原图的y_t， 去蜂窝之后的 dh_mask_t
    """
    _, imgs = get_image(args.data_path + args.image)
    y_t = np_to_torch(imgs).type(dtype)
    img_size = imgs.shape
    H, W = img_size[1], img_size[2]
    print("tyf img_size", img_size)
    img_gray = imgs[0]

    _, _, dh_mask_np = dehoneycomb_fft(
        img_gray,
        rmin_frac=0.05,
        rmax_frac=0.45,
        fc_scale=0.4,
        mask_sigma=10.0,
        baseline_sigma=15.0,
    )

    dh_mask_t = torch.from_numpy(dh_mask_np).to(device=device, dtype=torch.float32)
    dh_cache = {}

    """
    Detect core
    """
    _, points_xy, pitch, angle, debug = SR.detect_points_xy(args, img_gray)
    # Save detection overlays for show
    overlay_pts = SR._draw_points(img_gray, points_xy, color=(0, 0, 255), r=4)
    cv2.imwrite(os.path.join(args.outdir, "points_overlay.png"), overlay_pts)
    canvas_pts = SR.draw_points_on_blank((H, W), points_xy, radius=4, bg_value=255, color=(0, 0, 255))
    cv2.imwrite(os.path.join(args.outdir, "points_canvas.png"), canvas_pts)

    # Estimate g with robust fallback
    tmpl = SR.estimate_g_template(img_gray, points_xy, pitch=pitch, patch_scale=args.patch_scale,
                                  use_median=True, enforce_radial=True, max_patches=4000)
    g_np = tmpl.g.astype(np.float32)
    cv2.imwrite(os.path.join(args.outdir, 'g.png'), to_uint8(g_np))
    phi_np = build_phi_from_g(g_np, frac=0.25)
    cv2.imwrite(os.path.join(args.outdir, "phi_np.png"), to_uint8(phi_np))

    g_t = torch.from_numpy(g_np).to(device=device, dtype=torch.float32)[None, None, :, :]
    phi_t = torch.from_numpy(phi_np).to(device=device, dtype=torch.float32)[None, None, :, :]
    pts_t = torch.from_numpy(points_xy).to(device=device, dtype=torch.float32)
    mask_t = build_core_mask_from_points(pts_t, g_t, (H, W), thr=0.3).detach()  # [1,1,H,W]
    y_phi = torch_same_conv2d(y_t, phi_t)  # [1,1,H,W] 模糊一点
    c_obs = point_sample_bilinear(y_phi, pts_t, H, W).detach()  # [M] pts_t 采样的数值
    # sys.exit(0)

    """
    DIP image generator 在整张大图上
    """
    input_depth = 8
    padh, padw = args.kernel_size[0] - 1, args.kernel_size[1] - 1
    # net_input = get_noise(input_depth, 'noise', (H+padh, W+padw)).type(dtype)
    net_input_cpu = get_noise(input_depth, 'noise', (H + padh, W + padw)).detach().cpu()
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

    # Optimizer
    tv_loss = TVLoss(tv_loss_weight=args.tv_weight)
    optimizer = torch.optim.Adam([
        {'params': net.parameters()},
        {'params': net_kernel.parameters(), 'lr': 1e-4},
    ], lr=0.001)
    scheduler = MultiStepLR(optimizer, milestones=[700, 800, 900], gamma=0.5)

    reg_noise_std = 0.001

    # ---- 训练裁剪参数（你可以调小省显存）----
    # --- 顺序tile扫描参数 ---
    CENTER_HW = (384, 384)  # 中心ROI（参与loss）
    CONTEXT = 64  # 上下文边（不参与loss，但用于稳定边界）
    OVERLAP = 96  # 中心ROI之间的重叠（越大越稳，但步数更多）
    hc, wc = CENTER_HW
    stride_y = max(1, hc - OVERLAP)
    stride_x = max(1, wc - OVERLAP)
    # 预生成 tile 的 center 左上角坐标列表：从上到下、从左到右
    tile_centers = []
    for y0 in range(0, H, stride_y):
        y0 = min(y0, H - hc)
        for x0 in range(0, W, stride_x):
            x0 = min(x0, W - wc)
            tile_centers.append((y0, x0))
    num_tiles = len(tile_centers)
    print(f"[Tiling] hc,wc={hc},{wc} overlap={OVERLAP} stride={stride_y},{stride_x} tiles={num_tiles}")

    for step in tqdm(range(args.num_iter)):
        # step = 1
        # ---- 顺序tile：从左到右、从上到下（带重叠）----
        tile_idx = step % num_tiles
        y0, x0 = tile_centers[tile_idx]
        PATCH = hc + 2 * CONTEXT  # 例如 384 + 128 = 512，始终正方形
        # 以中心ROI左上角 (y0,x0) 推出理想 top/left
        top = y0 - CONTEXT
        left = x0 - CONTEXT
        # 回拉到合法范围，保证 patch 不越界且尺寸固定
        top = int(np.clip(top, 0, H - PATCH))
        left = int(np.clip(left, 0, W - PATCH))
        bot = top + PATCH
        rig = left + PATCH
        hin, win = PATCH, PATCH
        # 中心ROI在patch内的坐标（注意：因为 top/left 可能被回拉，cy/cx 不一定等于 CONTEXT）
        cy, cx = y0 - top, x0 - left
        # crop内点（局部坐标）
        m_in, pts_loc = select_points_in_rect(pts_t, top, left, hin, win)
        # print("hin, win, hc, wc",  hin, win, hc, wc) # hin, win, hc, wc 512 512 384 384

        # ---- 裁剪输入噪声（同一张全局噪声上裁剪）----
        net_in = net_input_cpu[:, :, top:top + hin + padh, left:left + win + padw].to(device=device,
                                                                                      dtype=torch.float32)
        # ---- 裁剪观测 y ----
        y_t_crop = y_t[:, :, top:top + hin, left:left + win]  # [1,1,hin,win]
        y_phi_crop = torch_same_conv2d(y_t_crop, phi_t)  # [1,1,hin,win]
        cv2.imwrite(os.path.join(args.outdir, "y_t_crop.png"), to_uint8(torch_to_np(y_t_crop).squeeze()))
        cv2.imwrite(os.path.join(args.outdir, "y_phi_crop.png"), to_uint8(torch_to_np(y_phi_crop).squeeze()))

        scheduler.step(step)
        optimizer.zero_grad()

        # ==================================================
        # DIP forward（crop内）
        # ==================================================

        net_input = net_in + reg_noise_std * torch.zeros(net_in.shape).type_as(
            net_in.data).normal_()

        out_x = net(net_input)
        k_free = net_kernel(net_input_kernel).view(-1, 1,
                                                   args.kernel_size[0],
                                                   args.kernel_size[1])
        k_free = k_free / (k_free.sum() + 1e-12)
        out_y = nn.functional.conv2d(out_x, k_free, padding=0, bias=None)
        cv2.imwrite(os.path.join(args.outdir, "out_y.png"), to_uint8(torch_to_np(out_y).squeeze()))
        b_phi = torch_same_conv2d(out_y, phi_t)
        cv2.imwrite(os.path.join(args.outdir, "b_phi.png"), to_uint8(torch_to_np(b_phi).squeeze()))

        # 只对中心ROI内的点算 c-loss，减少边缘不一致
        m_ctr = select_points_in_center(pts_loc, cy, cx, hc, wc)
        pts_ctr = pts_loc[m_ctr] # 暂时不使用

        # ==================================================
        # S - R（crop内）
        # ==================================================
        # S: convolve with phi then index at points
        c_pred_loc = point_sample_bilinear(b_phi, pts_loc, hin, win)  #
        c_pred_ctr = point_sample_bilinear(b_phi, pts_ctr, hin, win)  # [M_ctr] only center 暂时不使用

        # just show to check point is ok
        # y_crop_np = y_t_crop.detach().cpu().numpy()[0, 0]  # [hin,win] float
        # pts_loc_np = pts_loc.detach().cpu().numpy()  # [M,2] float (x,y)
        # pts_ctr_np = pts_ctr.detach().cpu().numpy()  # [M,2] float (x,y)
        # cv2.imwrite(os.path.join(args.outdir, "points_overlay_pts_loc.png"),
        #             SR._draw_points(y_crop_np, pts_loc_np, color=(0, 0, 255), r=4))
        # cv2.imwrite(os.path.join(args.outdir, "points_overlay_pts_ctr.png"),
        #             SR._draw_points(y_crop_np, pts_ctr_np, color=(0, 0, 255), r=4))

        # R：splat再g卷积, only center
        imp = splat_bilinear(c_pred_loc, pts_loc, (hin, win))
        y_hat = torch_same_conv2d(imp, g_t)
        cv2.imwrite(os.path.join(args.outdir, "y_hat.png"), to_uint8(torch_to_np(y_hat).squeeze()))

        y_fit = y_hat

        # ==================================================
        # Loss design
        # ==================================================

        # A) sampling-domain loss: match core measurements
        c_obs_loc = point_sample_bilinear(y_phi_crop, pts_loc, hin, win).detach()  # GT , [M_loc]
        loss_c = charbonnier(robust_norm(c_pred_loc) - robust_norm(c_obs_loc)).mean()

        # B) 只在 core 区域约束 y_fit ≈ y, 只在中心ROI算
        # mask_crop = build_core_mask_from_points(pts_loc, g_t, (hin, win), thr=0.3).detach()
        # cv2.imwrite(os.path.join(args.outdir, "mask_crop.png"), to_uint8(torch_to_np(mask_crop).squeeze()))
        # loss_pix = (charbonnier(y_fit - y_t_crop) * mask_crop).sum() / (mask_crop.sum() + 1e-8)
        loss_pix = (charbonnier(y_fit - y_t_crop)).mean()


        # C) dehoneycomb-domain loss
        def lowpass(x, k=9):
            # x: [1,1,H,W]
            return F.avg_pool2d(x, kernel_size=k, stride=1, padding=k // 2)

        if tile_idx not in dh_cache:
            y_t_crop_np = y_t_crop.detach().cpu().numpy()[0, 0]
            _, _, m_np = dehoneycomb_fft(       # 注意：输入就是 tile
                y_t_crop_np,
                rmin_frac=0.05,
                rmax_frac=0.45,
                fc_scale=0.4,
                mask_sigma=10.0,
                baseline_sigma=15.0,
            )
            dh_cache[tile_idx] = torch.from_numpy(m_np).to(device=device, dtype=torch.float32)
            cv2.imwrite(os.path.join(args.outdir, "m_np.png"), to_uint8(m_np).squeeze())
        dh_mask_crop = dh_cache[tile_idx]
        y_fit_dh = apply_fft_mask_torch(y_fit, dh_mask_crop)
        y_t_dh = apply_fft_mask_torch(y_t_crop, dh_mask_crop)
        loss_dh = charbonnier(y_fit_dh -y_t_dh).mean()
        cv2.imwrite(os.path.join(args.outdir, "y_fit_dh.png"), to_uint8(torch_to_np(y_fit_dh).squeeze()))
        cv2.imwrite(os.path.join(args.outdir, "y_t_dh.png"), to_uint8(torch_to_np(y_t_dh).squeeze()))



        # D) TV on cropped x (avoid padding influence)
        x_crop = out_x[:, :, padh // 2:padh // 2 + hin, padw // 2:padw // 2 + win]  # [1,1,hin,win]
        x_crop_c = x_crop[:, :, cy:cy + hc, cx:cx + wc]
        loss_tv = tv_loss(x_crop_c)

        # total loss
        total_loss = (1.0 * loss_c + 0.2 * loss_pix + 0.2 * loss_dh
                      + 1.0 * loss_tv)
        total_loss.backward()
        optimizer.step()

        # sys.exit()
        # =========================
        # 保存：用 tile stitching 输出全图 x，避免拼接缝
        # =========================
        if (step + 1) % args.save_frequency == 0 or (step + 1) == args.num_iter:
            x_full = stitch_x_from_tiles(
                net=net, net_input_cpu=net_input_cpu,
                H=H, W=W, padh=padh, padw=padw,
                tile_hw=CENTER_HW, context=CONTEXT,
                device=device, dtype=torch.float32
            )
            x_full_np = x_full.detach().cpu().numpy()
            cv2.imwrite(os.path.join(args.outdir, f"x_full_{step + 1:05d}.png"), to_uint8(x_full_np))

    print(f'Done. Results saved to {args.outdir}')


if __name__ == '__main__':
    main()
