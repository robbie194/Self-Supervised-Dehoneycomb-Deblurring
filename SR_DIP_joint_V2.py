import argparse
import os
from typing import Tuple

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm

# Reuse utilities and S/R pieces from SR_model
import SR_model as SR

from networks.skip import skip
from networks.fcn import fcn
from utils.common_utils import get_noise, np_to_torch, torch_to_np
from loss.TVLoss import TVLoss

"""
2025.12.27
V1: Designed by AI
V2: change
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


def main():
    parser = argparse.ArgumentParser(description='Joint deblur + de-honeycomb (SR + DIP)')
    parser.add_argument('--data_path', type=str, default='datasets/fibre/', help='folder of input image (same as SR_model)')
    parser.add_argument('--image', type=str, default='Image_20251130053749926_crop_1.png', help='image filename (same as SR_model)')
    parser.add_argument('--outdir', type=str, default='results/fibre_joint', help='output directory')
    parser.add_argument('--num_iter', type=int, default=1500)
    parser.add_argument('--kernel_size', type=int, nargs=2, default=[31, 31])
    parser.add_argument('--patch_scale', type=float, default=0.7, help='template g patch scale')
    parser.add_argument('--save_frequency', type=int, default=200)
    parser.add_argument('--mu_phys', type=float, default=2.0)
    parser.add_argument('--tv_weight', type=float, default=1e-6)

    # Detection mode and FFT params
    parser.add_argument("--detect_mode", type=str, default="fft", choices=["fft", "spatial"],
                        help="Use frequency-domain lattice detection (fft) or local-spatial peaks (spatial)")
    parser.add_argument("--fft_topk", type=int, default=12, help="Top-K FFT peaks to consider")
    parser.add_argument("--fft_minrad_frac", type=float, default=0.05, help="Min radius fraction for FFT annulus mask")
    parser.add_argument("--fft_maxrad_frac", type=float, default=0.45, help="Max radius fraction for FFT annulus mask")
    parser.add_argument("--fft_peak_sep", type=int, default=8, help="Minimum pixel separation between FFT peaks")
    parser.add_argument("--offset_steps", type=int, default=20, help="Grid search steps for lattice offset optimization")

    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # 1) Load and preprocess
    # Match SR_model reading convention (concatenation)
    img_gray = SR.read_gray(args.data_path + args.image)
    y = SR.preprocess(img_gray)  # [0,1]
    H, W = y.shape
    print("H, W", H, W)
    cv2.imwrite(os.path.join(args.outdir, "y.png"), to_uint8(y))


    # 2) Detect core
    debug = {}
    points_xy = None
    pitch = None
    angle = None
    if args.detect_mode == "fft":
        # FFT estimate pitch and angle
        pitch_fft, angle_fft, fft_mag, peak_coords = SR.fft_estimate_pitch_angle(
            y,
            top_k=args.fft_topk,
            min_rad_frac=args.fft_minrad_frac,
            max_rad_frac=args.fft_maxrad_frac,
            peak_sep=args.fft_peak_sep,
        )
        debug["pitch_fft"] = None if pitch_fft is None else float(pitch_fft)
        debug["angle_deg"] = None if angle_fft is None else float(np.degrees(angle_fft))
        debug["num_fft_peaks"] = int(len(peak_coords))

        # Save FFT magnitude (log scaled)
        mag = np.log1p(np.abs(fft_mag)).astype(np.float32)
        mag = mag / (mag.max() + 1e-8)
        cv2.imwrite(os.path.join(args.outdir, "fft_mag.png"), to_uint8(mag))

        # Mark peaks on FFT image for inspection
        fft_bgr = cv2.cvtColor(to_uint8(mag), cv2.COLOR_GRAY2BGR)
        for (py, px) in peak_coords:
            cv2.circle(fft_bgr, (int(px), int(py)), 4, (0, 0, 255), 1)
        cv2.imwrite(os.path.join(args.outdir, "fft_mag_peaks.png"), fft_bgr)

        if (pitch_fft is not None):
            pitch = float(pitch_fft)
            # Use DoG response for offset + angle optimization
            resp = SR.dog_bandpass(y, sigma1=1.2, sigma2=4.0)
            resp = (resp - resp.min())
            resp = resp / (resp.max() + 1e-8)
            cv2.imwrite(os.path.join(args.outdir, "response.png"), to_uint8(resp))

            # If no reliable angle from FFT, search it in [0, 60°)
            if angle_fft is None:
                print("Warnning... angle_fft is None !!!")
            else:
                angle = float(angle_fft)

                # 在一堆候选“晶格平移偏移 (ox, oy)”里做网格搜索，
                # 找出那个能让“六角晶格点”落在 resp 响应图高值区域最多的偏移。
                ox, oy = SR.optimize_lattice_offset(resp, pitch, angle, steps=int(args.offset_steps))
            debug["offset_x"] = float(ox)
            debug["offset_y"] = float(oy)
            lattice_xy = SR.generate_hex_points((H, W), pitch, angle, (ox, oy))

            # Build a robust score map to guide local search
            # Use enhanced map similar to spatial_advanced
            resp_dog = dog_bandpass(y, sigma1=1.2, sigma2=4.0)
            resp_dog = np.clip(resp_dog, 0.0, None)
            th = _local_tophat(y, radius=max(3, int(0.2 * pitch)))
            enh = normalize01(0.7 * resp_dog + 0.3 * th)
            # Matched filter near expected core radius; fuse blob+ring responses
            rad = max(2.0, float(0.25 * pitch))
            score_blob = _matched_filter_multiscale(enh, [0.7 * rad, 1.0 * rad, 1.3 * rad])
            # ring filter helps when cores appear as donuts due to defocus
            ksize = int(2 * np.ceil(3 * 1.2 * rad) + 1)
            ring = _ring_kernel(ksize, sigma_inner=0.6 * rad, sigma_outer=1.2 * rad)
            score_ring = cv2.filter2D(enh, -1, ring, borderType=cv2.BORDER_REPLICATE).astype(np.float32)
            # Normalize and fuse
            sb = normalize01(np.clip(_local_norm(score_blob, k=31), 0.0, None))
            sr = normalize01(np.clip(_local_norm(score_ring, k=31), 0.0, None))
            score = normalize01(0.9 * sb + 0.1 * sr)  # 0.7, 0.3 Image_20251130043828722_crop_1.png

            cv2.imwrite(os.path.join(args.outdir, "fft_guided_score.png"), to_uint8(score))

            # Guided refinement: ensure one point per lattice site
            search_r = 0.5 * pitch
            points_xy, peak_vals = guided_refine_points(score, lattice_xy, search_radius=search_r, exclude_border=2, orig=y)

            # De-duplicate overly dense local clusters (e.g., split peaks)
            min_sep = 0.5 * pitch
            points_xy, peak_vals, keep_idx = deduplicate_close_points(points_xy, peak_vals, min_sep=min_sep)

            # Score-driven additions: rescue strong peaks far from lattice predictions
            add_xy, add_vals = select_strong_score_peaks(
                score, points_xy, pitch,
                quantile=0.9975, sep_frac=0.45, max_frac=0.12
            )
            if add_xy.shape[0] > 0:
                points_xy = np.concatenate([points_xy, add_xy], axis=0)
                peak_vals = np.concatenate([peak_vals, add_vals], axis=0)
                points_xy, peak_vals, _ = deduplicate_close_points(points_xy, peak_vals, min_sep=min_sep)

            debug["dedup_min_sep"] = float(min_sep)
            debug["dedup_kept"] = int(points_xy.shape[0])
            debug["guided_search_radius"] = float(search_r)
            debug["guided_min_max"] = [float(peak_vals.min()) if peak_vals.size else 0.0,
                                       float(peak_vals.max()) if peak_vals.size else 0.0]


    # 2) Detect lattice + estimate template g
    det = SR.run_core_detection(img_gray)
    points_xy = det.points_xy.astype(np.float32)
    pitch = float(det.pitch)
    # Estimate g with robust fallback
    try:
        tmpl = SR.estimate_g_template(img_gray, points_xy, pitch=pitch, patch_scale=args.patch_scale,
                                      use_median=True, enforce_radial=True, max_patches=4000)
        g_np = tmpl.g.astype(np.float32)
    except Exception as e:
        # Fallback: simple isotropic Gaussian template based on pitch
        r = float(np.clip(args.patch_scale * pitch, 6.0, 60.0))
        P = int(2 * int(np.ceil(r)) + 1)
        if P % 2 == 0:
            P += 1
        # choose sigma so that kernel decays near border
        rad = (P - 1) / 2.0
        sigma = max(1.0, 0.35 * float(pitch))
        g_np = SR._gaussian_kernel(P, sigma)
        print('[g fallback] using Gaussian P=%d sigma=%.2f (reason: %s)' % (P, sigma, str(e)))
    phi_np = build_phi_from_g(g_np, frac=0.25)

    # Save diagnostics
    cv2.imwrite(os.path.join(args.outdir, 'g.png'), to_uint8(g_np))
    overlay = SR._draw_points(img_gray, points_xy, color=(0, 0, 255), r=3)
    cv2.imwrite(os.path.join(args.outdir, 'points_overlay.png'), overlay)

    # 3) Build torch tensors
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    y_t = torch.from_numpy(y).to(device=device, dtype=torch.float32)[None, None, :, :]
    g_t = torch.from_numpy(g_np).to(device=device, dtype=torch.float32)[None, None, :, :]
    phi_t = torch.from_numpy(phi_np).to(device=device, dtype=torch.float32)[None, None, :, :]
    pts_t = torch.from_numpy(points_xy).to(device=device, dtype=torch.float32)

    # DIP image generator
    input_depth = 8
    net_input = get_noise(input_depth, 'noise', (H, W)).to(device)
    net = skip(input_depth, 1,
               num_channels_down=[128, 128, 128, 128, 128],
               num_channels_up=[128, 128, 128, 128, 128],
               num_channels_skip=[16, 16, 16, 16, 16],
               upsample_mode='bilinear',
               need_sigmoid=True, need_bias=True, pad='reflection', act_fun='LeakyReLU').to(device)

    # Kernel generators: free (FCN) + physics (2-Gaussian)
    n_k = 200
    net_input_kernel = torch.randn(1, n_k, device=device)
    net_kernel = fcn(n_k, args.kernel_size[0] * args.kernel_size[1]).to(device)
    psf = PhysicsPSF(ksize_hw=(args.kernel_size[0], args.kernel_size[1])).to(device)

    # Scale and bias for rendering
    s_raw = nn.Parameter(torch.tensor(1.0))
    o_bias = nn.Parameter(torch.tensor(0.0))

    # Losses
    tv_loss = TVLoss(tv_loss_weight=args.tv_weight)
    mse = nn.MSELoss()

    # Optimizer
    optimizer = torch.optim.Adam([
        {'params': net.parameters(), 'lr': 1e-3},
        {'params': net_kernel.parameters(), 'lr': 1e-4},
        {'params': psf.parameters(), 'lr': 1e-4},
        {'params': [s_raw, o_bias], 'lr': 5e-3},
    ])

    reg_noise_std = 0.001
    net_input_saved = net_input.detach().clone()

    for it in tqdm(range(args.num_iter)):
        optimizer.zero_grad()

        # input reg
        net_input = net_input_saved + reg_noise_std * torch.randn_like(net_input_saved)

        # image and kernels
        x = net(net_input)  # [1,1,H,W]
        k_free = net_kernel(net_input_kernel).view(1, 1, args.kernel_size[0], args.kernel_size[1])
        k_phys = psf()
        # simple convex fusion parameter can be added; keep free kernel dominant initially
        k = k_free
        k = k / (k.sum() + 1e-12)

        # blur image
        b = torch_same_conv2d(x, k)  # [1,1,H,W]

        # sampling S: convolve with phi then index at points
        b_phi = torch_same_conv2d(b, phi_t)  # [1,1,H,W]
        ys = torch.clamp(pts_t[:, 1].round().long(), 0, H - 1)
        xs = torch.clamp(pts_t[:, 0].round().long(), 0, W - 1)
        c = b_phi[0, 0, ys, xs].contiguous()  # [M]

        # rendering R: scatter amplitudes then convolve with g
        imp = scatter_impulse(c, pts_t, (H, W))  # [1,1,H,W]
        y_hat = torch_same_conv2d(imp, g_t)

        # affine fit
        s = F.softplus(s_raw)
        y_fit = s * y_hat + o_bias

        # losses: data + TV + physics consistency (optional)
        loss = mse(y_fit, y_t) + tv_loss(x)
        if args.mu_phys > 0:
            loss = loss + args.mu_phys * (k_free - k_phys).pow(2).mean()

        loss.backward()
        optimizer.step()

        if (it + 1) % args.save_frequency == 0 or it + 1 == args.num_iter:
            x_np = x.detach().clamp(0, 1).cpu().numpy()[0, 0]
            y_hat_np = y_hat.detach().cpu().numpy()[0, 0]
            k_np = k.detach().cpu().numpy()[0, 0]

            cv2.imwrite(os.path.join(args.outdir, f'x_{it+1:05d}.png'), to_uint8(x_np))
            cv2.imwrite(os.path.join(args.outdir, f'y_hat_{it+1:05d}.png'), to_uint8(y_hat_np))
            # upscale kernel for viz
            k_v = to_uint8(k_np / (k_np.max() + 1e-12))
            k_big = cv2.resize(k_v, (0, 0), fx=10, fy=10, interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(args.outdir, f'k_{it+1:05d}.png'), k_big)

    print(f'Done. Results saved to {args.outdir}')


if __name__ == '__main__':
    main()
