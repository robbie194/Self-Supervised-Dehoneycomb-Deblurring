import argparse
import os
import sys
import warnings
from typing import List, Tuple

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

V8: 基于V3, 认为v3是好的， 那就把大图像，分别裁切，分别训练，最后拼接

"""


def robust_norm(v):
    med = v.median()
    mad = (v - med).abs().median() + 1e-6
    return (v - med) / mad


def patch_to_y_t(patch_np: np.ndarray, dtype, device=None) -> torch.Tensor:
    """
    patch_np 必须是 (C,H,W) 或 (H,W) 或 (H,W,C)
    输出永远是 (1,C,H,W)
    """
    if patch_np.ndim == 2:
        # (H,W) -> (1,H,W)
        patch_np = patch_np[None, ...]
    elif patch_np.ndim == 3:
        # 如果是 HWC 就转 CHW
        if patch_np.shape[-1] in (1, 3) and patch_np.shape[0] not in (1, 3):
            patch_np = np.transpose(patch_np, (2, 0, 1))
        # 否则默认已经是 CHW
    else:
        raise ValueError(f"Unsupported patch_np.ndim={patch_np.ndim}")

    t = torch.from_numpy(patch_np).unsqueeze(0)  # (1,C,H,W)
    if device is not None:
        t = t.to(device)
    return t.type(dtype)

def _to_uint8_img(arr_hw_or_hwc: np.ndarray) -> np.ndarray:
    """
    把 (H,W) 或 (H,W,C) 的 numpy 转成 uint8，用于保存。
    支持 float[0,1] / float[0,255] / uint8。
    """
    a = arr_hw_or_hwc
    if a.dtype == np.uint8:
        return a

    a = a.astype(np.float32)
    # 尝试判断范围
    if a.max() <= 1.0 + 1e-6:
        a = a * 255.0
    a = np.clip(a, 0, 255).astype(np.uint8)
    return a


def sliding_crop_and_save(
    imgs: np.ndarray,
    patch_size: int,
    overlap: int,
    save_dir: str,
    prefix: str = "patch",
):
    """
    imgs: (C,H,W) 或 (H,W,C) 或 (H,W)
    patch_size: 子图边长（正方形）
    overlap: 重叠像素（>=0 且 < patch_size）
    save_dir: 保存目录
    prefix: 文件名前缀

    return:
      patches: list[np.ndarray]  # 每个 patch，形状与输入一致（(C,ps,ps) 或 (ps,ps,C) 或 (ps,ps)）
      coords: list[tuple]        # (y0, x0, y1, x1) 对应原图坐标
    """
    assert patch_size > 0
    assert 0 <= overlap < patch_size
    os.makedirs(save_dir, exist_ok=True)

    # 统一成 (C,H,W) 便于裁切
    orig = imgs
    if imgs.ndim == 2:
        # (H,W) -> (1,H,W)
        imgs_chw = imgs[None, ...]
    elif imgs.ndim == 3:
        if imgs.shape[0] in (1, 3) and imgs.shape[1] != 3 and imgs.shape[2] != 3:
            # 很可能是 (C,H,W)
            imgs_chw = imgs
        else:
            # 认为是 (H,W,C) -> (C,H,W)
            imgs_chw = np.transpose(imgs, (2, 0, 1))
    else:
        raise ValueError(f"Unsupported imgs.ndim={imgs.ndim}")

    C, H, W = imgs_chw.shape
    stride = patch_size - overlap

    # 生成所有起点，保证覆盖边缘：最后一个起点贴到 H-patch_size / W-patch_size
    y_starts = list(range(0, max(H - patch_size + 1, 1), stride))
    x_starts = list(range(0, max(W - patch_size + 1, 1), stride))

    if len(y_starts) == 0:
        y_starts = [0]
    if len(x_starts) == 0:
        x_starts = [0]

    last_y = H - patch_size
    last_x = W - patch_size
    if last_y < 0 or last_x < 0:
        raise ValueError(
            f"Image too small: H={H}, W={W}, patch_size={patch_size}. "
            f"请把 patch_size 调小，或先 pad。"
        )

    if y_starts[-1] != last_y:
        y_starts.append(last_y)
    if x_starts[-1] != last_x:
        x_starts.append(last_x)

    patches = []
    coords = []
    fnames = []

    idx = 0

    # 从上到下、从左到右
    for y0 in y_starts:
        for x0 in x_starts:
            y1 = y0 + patch_size
            x1 = x0 + patch_size
            patch_chw = imgs_chw[:, y0:y1, x0:x1]
            assert patch_chw.shape[1] == patch_size and patch_chw.shape[2] == patch_size

            # 保存：根据通道数保存灰度或RGB
            if C == 1:
                patch_hw = patch_chw[0]  # (H,W)
                out_arr = _to_uint8_img(patch_hw)
                im = Image.fromarray(out_arr, mode="L")
            elif C == 3:
                patch_hwc = np.transpose(patch_chw, (1, 2, 0))  # (H,W,C)
                out_arr = _to_uint8_img(patch_hwc)
                im = Image.fromarray(out_arr, mode="RGB")
            else:
                # 其他通道数：只保存前三通道做可视化，避免 Image 不支持
                patch_hwc = np.transpose(patch_chw[:3], (1, 2, 0))
                out_arr = _to_uint8_img(patch_hwc)
                im = Image.fromarray(out_arr, mode="RGB")

            fname = f"{prefix}_{idx:05d}_y{y0}_x{x0}.png"
            im.save(os.path.join(save_dir, fname))

            # patch 输出保持和输入一致的维度习惯（你后面算FFT一般用 (H,W) 或 (C,H,W) 都行）
            patches.append(patch_chw if (orig.ndim == 3 and orig.shape[0] in (1,3)) or orig.ndim == 2 else np.transpose(patch_chw, (1,2,0)))
            coords.append((y0, x0, y1, x1))
            fnames.append(fname)
            idx += 1

    return patches, coords, fnames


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


def render_sparse_values_on_white(points_xy: torch.Tensor,
                                  values: torch.Tensor,
                                  shape_hw: Tuple[int, int],
                                  radius: int = 2) -> np.ndarray:
    """Render point values as a white-background 2D image."""
    h, w = shape_hw
    canvas = np.full((h, w), 255, dtype=np.uint8)
    if points_xy.numel() == 0 or values.numel() == 0:
        return canvas

    pts = points_xy.detach().cpu().numpy()
    vals = values.detach().cpu().numpy().astype(np.float32)
    vmin, vmax = float(vals.min()), float(vals.max())
    if vmax - vmin < 1e-8:
        vals_n = np.zeros_like(vals, dtype=np.float32)
    else:
        vals_n = (vals - vmin) / (vmax - vmin)

    # White background + darker dots for larger values.
    pix_vals = (255.0 - vals_n * 255.0).clip(0, 255).astype(np.uint8)
    for (x, y), pv in zip(pts, pix_vals):
        xi = int(np.clip(np.round(x), 0, w - 1))
        yi = int(np.clip(np.round(y), 0, h - 1))
        cv2.circle(canvas, (xi, yi), radius, int(pv), -1, lineType=cv2.LINE_AA)
    return canvas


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



def do_patch(img_gray, sub_dir, patch_size, args, dtype, device):
    outdir = str(os.path.join(args.outdir, sub_dir))
    os.makedirs(outdir, exist_ok=True)
    print("outdir", outdir)
    cv2.imwrite(os.path.join(outdir, "img_gray.png"), img_gray*255)

    y_t = patch_to_y_t(img_gray, dtype=dtype, device=device)
    print("tyf y_t", y_t.shape)
    H, W = patch_size, patch_size

    # 得到去蜂窝之后的伪GT
    dh_out_np, dh_mag_np, dh_mask_np = dehoneycomb_fft(
        img_gray,
        rmin_frac=0.05,
        rmax_frac=0.45,
        fc_scale=0.4,
        mask_sigma=10.0,
        baseline_sigma=15.0,
    )

    cv2.imwrite(os.path.join(outdir, 'input.png'), to_uint8(img_gray))
    cv2.imwrite(os.path.join(outdir, 'dh_mag_np.png'), to_uint8(np.log1p(dh_mag_np)))
    cv2.imwrite(os.path.join(outdir, 'dh_mask_np.png'), to_uint8(dh_mask_np))
    cv2.imwrite(os.path.join(outdir, 'dh_out_np.png'), to_uint8(dh_out_np))



    dh_mask_t = torch.from_numpy(dh_mask_np).to(device=device, dtype=torch.float32)
    # Detect core
    _, points_xy, pitch, angle, debug = SR.detect_points_xy(args, img_gray, outdir)
    # Save detection overlays
    overlay_pts = SR._draw_points(img_gray, points_xy, color=(0, 0, 255), r=4)
    cv2.imwrite(os.path.join(outdir, "points_overlay.png"), overlay_pts)
    canvas_pts = SR.draw_points_on_blank((H, W), points_xy, radius=4, bg_value=255, color=(0, 0, 255))
    cv2.imwrite(os.path.join(outdir, "points_canvas.png"), canvas_pts)

    # Estimate g with robust fallback
    tmpl = SR.estimate_g_template(img_gray, points_xy, pitch=pitch, patch_scale=args.patch_scale,
                                  use_median=True, enforce_radial=True, max_patches=4000)
    g_np = tmpl.g.astype(np.float32)
    cv2.imwrite(os.path.join(outdir, 'g.png'), to_uint8(g_np))
    phi_np = build_phi_from_g(g_np, frac=0.25)
    cv2.imwrite(os.path.join(outdir, "phi_np.png"), to_uint8(phi_np))
    g_t = torch.from_numpy(g_np).to(device=device, dtype=torch.float32)[None, None, :, :]
    phi_t = torch.from_numpy(phi_np).to(device=device, dtype=torch.float32)[None, None, :, :]
    pts_t = torch.from_numpy(points_xy).to(device=device, dtype=torch.float32)

    """
    DIP image generator
    """

    input_depth = 8
    padh, padw = args.kernel_size[0] - 1, args.kernel_size[1] - 1
    net_input = get_noise(input_depth, 'noise', (H + padh, W + padw)).type(dtype)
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

    # Scale and bias for rendering
    s_raw = nn.Parameter(torch.tensor(1.0))
    o_bias = nn.Parameter(torch.tensor(0.0))

    # Losses
    tv_loss = TVLoss(tv_loss_weight=args.tv_weight)

    # Optimizer
    optimizer = torch.optim.Adam([
        {'params': net.parameters()},
        {'params': net_kernel.parameters(), 'lr': 1e-4},
        {'params': [s_raw, o_bias], 'lr': 5e-3},
    ], lr=0.001)
    scheduler = MultiStepLR(optimizer, milestones=[700, 800, 900], gamma=0.5)

    reg_noise_std = 0.001
    net_input_saved = net_input.detach().clone()
    print("tyf net_input_saved", net_input_saved.shape)

    y_phi = torch_same_conv2d(y_t, phi_t)  # [1,1,H,W]
    c_obs = point_sample_bilinear(y_phi, pts_t, H, W).detach()  # [M] 不参与梯度, GT, for loss A
    c_obs_map = render_sparse_values_on_white(pts_t, c_obs, (H, W), radius=3)
    cv2.imwrite(os.path.join(outdir, "c_obs_map.png"), c_obs_map)
    mask_t = build_core_mask_from_points(pts_t, g_t, (H, W), thr=0.3).detach()  # for loss B
    cv2.imwrite(os.path.join(outdir, "mask_t.png"), to_uint8(torch_to_np(mask_t).squeeze()))


    # sys.exit()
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
        k_free = k_free / (k_free.sum() + 1e-12)
        out_y = nn.functional.conv2d(out_x, k_free, padding=0, bias=None)

        # out_phi = out_y
        # out_phi = torch_same_conv2d(out_y, phi_t)  # [1,1,H,W]
        out_phi = out_y
        cv2.imwrite(os.path.join(outdir, "out_phi.png"), to_uint8(torch_to_np(out_phi).squeeze()))

        sigma = 0  # px, try 0.25~0.6
        pts_use = pts_t + sigma * torch.randn_like(pts_t)

        # S: convolve with phi then index at points
        c_pred = point_sample_bilinear(out_phi, pts_use, H, W)  # [M]
        c_pred_map = render_sparse_values_on_white(pts_use, c_pred, (H, W), radius=3)
        cv2.imwrite(os.path.join(outdir, "c_pred_map.png"), c_pred_map)

        # R: scatter impulses then convolve with g
        # imp = scatter_impulse(c_pred, pts_use, (H, W))  # [1,1,H,W]
        imp = splat_bilinear(c_pred, pts_use, (H, W))
        y_hat = torch_same_conv2d(imp, g_t)  # [1,1,H,W]
        cv2.imwrite(os.path.join(outdir, "y_hat.png"), to_uint8(torch_to_np(y_hat).squeeze()))
        # affine
        y_fit = s_raw * y_hat + o_bias
        cv2.imwrite(os.path.join(outdir, "y_fit.png"), to_uint8(torch_to_np(y_fit).squeeze()))

        # --- Loss design ---
        # A) sampling-domain loss: match core measurements
        # 高斯模糊后在采样位置的数值 =  预测结果卷积模糊后采样位置结果
        loss_c = charbonnier(robust_norm(c_pred) - robust_norm(c_obs)).mean()

        # B) 只在 core 区域约束 y_fit ≈ y
        # 原始采集到的蜂窝图 = 渲染后卷积后蜂窝图
        loss_pix = (charbonnier(y_fit - y_t) * mask_t).sum() / (mask_t.sum() + 1e-8)

        # C) dehoneycomb-domain loss
        # 原始采集到的蜂窝图,高斯滤波 = 渲染后卷积后蜂窝图,高斯滤波
        def lowpass(x, k=9):
            # x: [1,1,H,W]
            return F.avg_pool2d(x, kernel_size=k, stride=1, padding=k // 2)

        y_fit_dh = apply_fft_mask_torch(y_fit, dh_mask_t)
        y_t_dh = apply_fft_mask_torch(y_t, dh_mask_t)
        loss_dh = 0
        for k in [5, 9, 15]:
            loss_dh += charbonnier(lowpass(y_fit_dh, k) - lowpass(y_t_dh, k)).mean()
        loss_dh /= 3
        cv2.imwrite(os.path.join(outdir, "y_fit_dh.png"), to_uint8(torch_to_np(y_fit_dh).squeeze()))
        cv2.imwrite(os.path.join(outdir, "y_t_dh.png"), to_uint8(torch_to_np(y_t_dh).squeeze()))

        # D) TV on cropped x (avoid padding influence)
        x_crop = out_x[:, :, padh // 2:padh // 2 + H, padw // 2:padw // 2 + W]
        loss_tv = tv_loss(x_crop)

        # total loss
        total_loss = (0.1 * loss_c + 0.5 * loss_pix + 0.8 * loss_dh
                      + 1.0 * loss_tv)

        total_loss.backward()
        optimizer.step()

        # just for save
        if (step + 1) % args.save_frequency == 0 or step + 1 == args.num_iter:

            # 1) save image x (cropped back to original size)
            out_x_np = torch_to_np(out_x).squeeze()
            out_x_np = out_x_np[padh // 2:padh // 2 + H, padw // 2:padw // 2 + W]
            # print("out_x_np", np.max(out_x_np), np.min(out_x_np))
            imsave(os.path.join(outdir, f'x_{args.kernel_size[0]}.png'),
                   (out_x_np * 255).astype(np.uint8))

            # 2) side-by-side origin and restored
            imgs_8 = (img_gray * 255).astype(np.uint8)
            out_8 = (out_x_np * 255).astype(np.uint8)
            if imgs_8.shape[0] != out_8.shape[0]:
                raise ValueError("两张图片的高度不一致，无法水平拼接。")
            gap = np.ones((imgs_8.shape[0], 10), dtype=np.uint8) * 255
            combined = np.hstack((imgs_8, gap, out_8))
            Image.fromarray(combined).save(os.path.join(outdir,
                                                        f'compare_{args.kernel_size[0]}.png'))

            # 3) save kernels (mix, free, phys) upscaled for visualization
            k_np = torch_to_np(k_free).squeeze()
            k_np = k_np / (k_np.max() + 1e-12)
            k_np = (k_np - k_np.min()) / (k_np.max() - k_np.min() + 1e-12)
            k_8 = (k_np * 255).astype(np.uint8)
            scale = max(1, 10)
            k_big = cv2.resize(k_8, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            imsave(os.path.join(outdir,
                                f'k_{args.kernel_size[0]}.png'), k_big)
    print(f'Done. Results saved to {outdir}')



def main():
    parser = argparse.ArgumentParser(description='Joint deblur + de-honeycomb (SR + DIP)')
    parser.add_argument('--data_path', type=str, default='datasets/fibre/', help='folder of input image (same as SR_model)')

    parser.add_argument('--image', type=str,
                        default='crop_00006_y336_x336.png',
                        help='image filename (same as SR_model)')


    parser.add_argument('--outdir', type=str, default='results/fibre_joint', help='output directory')
    parser.add_argument('--num_iter', type=int, default=800)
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

    _, imgs = get_image(args.data_path + args.image)
    print("tyf img_size", imgs.shape)  # (C,H,W)

    # 开始裁切
    patch_size = 400  # 你想要的小图尺寸
    overlap = 256  # 重叠像素，按需求调（例如 0 / 32 / 64 / 128）
    save_dir = "debug_crops"

    patches, coords, fnames = sliding_crop_and_save(
        imgs=imgs,
        patch_size=patch_size,
        overlap=overlap,
        save_dir=str(os.path.join(args.outdir, save_dir)),
        prefix="crop",
    )
    print(f"Saved {len(patches)} patches to {save_dir}")
    print("First 3 coords:", coords[:3])
    print("First 3 fnames:", fnames[:3])

    # 对每个patch分别计算, 得到多个 img_gray
    for i, patch in enumerate(patches):
        # patch 可能是 (C,ps,ps)，如果是RGB你也可以先转灰度
        if patch.ndim == 3:
            # (C,H,W)
            # print("patch.ndim == 3")
            if patch.shape[0] == 3:
                # 转灰度（简单加权，你也可以用更严格的方式）
                img_gray = 0.299 * patch[0] + 0.587 * patch[1] + 0.114 * patch[2]
            else:
                img_gray = patch[0]
        else:
            print("patch.shape[0] !=3")
            img_gray = patch  # (H,W)
        sub_dir = os.path.splitext(fnames[i])[0]
        sub_dir = save_dir
        do_patch(img_gray, sub_dir, patch_size, args, dtype, device)
        print("Finished -------------------------", i, sub_dir)
        break
    print("Finished all !!!!!!!!!")


if __name__ == '__main__':
    main()
