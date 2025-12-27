from __future__ import print_function
import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image

from loss.TVLoss import TVLoss
from networks.skip import skip
from networks.fcn import fcn
import glob
from skimage.io import imsave
import warnings
from tqdm import tqdm
from torch.optim.lr_scheduler import MultiStepLR
from utils.common_utils import *

"""
2025.11.26  失败
V5: Multicore fiber self-supervised restoration with structured honeycomb mask h(u) and hybrid kernel.
y ≈ h(u) ⊙ (k ⊗ x), where:
 - k = convex(free FCN kernel, physics PSF), physics consistency regularizes k.
 - h(u) is a low-parameter honeycomb multiplicative mask parameterized by lattice pitch/angle, shared spot sigma_h,
   low-res gain field (per-core gains via sampling, nonnegative) and global vignette (nonnegative). Enforce mean(h)=1.
 - Optionally initialize lattice from FFT magnitude peaks (pitch/angle).
 
"""


def estimate_hex_from_fft(img_np, top_k=12, min_rad_frac=0.05, max_rad_frac=0.45, peak_sep=8):
    """Estimate hex lattice pitch (pixels) and angle (radians) from a single image via FFT peaks.
    Returns (pitch_est, angle_est) or (None, None) if failed.
    """
    try:
        img = img_np.astype(np.float32)
        img = (img - img.min()) / (img.max() - img.min() + 1e-12)
        H, W = img.shape
        # window to reduce edges
        wy = np.hanning(H)[:, None]
        wx = np.hanning(W)[None, :]
        win = wy * wx
        imgw = img * win
        Fmag = np.abs(np.fft.fftshift(np.fft.fft2(imgw)))
        # remove low/high freq
        cy, cx = H // 2, W // 2
        Y, X = np.ogrid[:H, :W]
        R = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
        rmin = min_rad_frac * min(H, W)
        rmax = max_rad_frac * min(H, W)
        mask = (R >= rmin) & (R <= rmax)
        Fm = Fmag * mask
        # simple peak picking with non-max suppression
        flat_idx = np.argsort(Fm.ravel())[::-1]
        peaks = []
        for idx in flat_idx:
            if Fm.ravel()[idx] <= 0:
                break
            y = idx // W
            x = idx % W
            if len(peaks) == 0:
                peaks.append((y, x))
            else:
                ok = True
                for (py, px) in peaks:
                    if (y - py) ** 2 + (x - px) ** 2 < peak_sep ** 2:
                        ok = False
                        break
                if ok:
                    peaks.append((y, x))
            if len(peaks) >= top_k:
                break
        if len(peaks) == 0:
            return None, None
        # compute radii/angles in cycles per pixel
        frs = []
        angs = []
        for (y, x) in peaks:
            fy = (y - cy) / float(H)
            fx = (x - cx) / float(W)
            fr = np.sqrt(fx ** 2 + fy ** 2)
            if fr <= 1e-6:
                continue
            frs.append(fr)
            angs.append(np.arctan2(fy, fx))
        if len(frs) == 0:
            return None, None
        fr_med = np.median(frs)
        pitch_est = 1.0 / max(fr_med, 1e-6)  # pixels
        # choose angle of the peak closest to +x axis
        angs = np.array(angs, dtype=np.float32)
        # map to [0, pi)
        angs = np.mod(angs, np.pi)
        # pick angle with minimal absolute value or cluster around 60-deg multiples
        angle_est = float(angs[np.argmin(np.abs(angs))])
        return pitch_est, angle_est
    except Exception:
        return None, None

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

class HoneycombMask(nn.Module):
    """
    Structured multiplicative mask h(u) for multicore fiber:
      h(u) = v(u) * sum_m a_m * exp(-||u - p_m||^2 / (2*sigma_h^2))
    - p_m: hex lattice centers from pitch (pixels) and angle (radians), centered in image.
    - a_m: per-core gain sampled from a low-res gain field (nonnegative via softplus).
    - v(u): global vignette (nonnegative low-res field).
    - sigma_h: shared core spot width (pixels), learnable.
    - mean(h)=1 enforced.
    """
    def __init__(self, frame_hw, pitch_init=12.0, angle_init_deg=0.0, sigma_h_init=1.5,
                 gain_grid_hw=(16, 16), vig_grid_hw=(8, 8), min_pitch=3.0):
        super().__init__()
        self.H, self.W = int(frame_hw[0]), int(frame_hw[1])
        ys = torch.arange(self.H).float()
        xs = torch.arange(self.W).float()
        yy, xx = torch.meshgrid(ys, xs)
        self.register_buffer('Y', yy)
        self.register_buffer('X', xx)
        self.min_pitch = float(min_pitch)

        # learnable scalars
        self.pitch_raw = nn.Parameter(torch.tensor(np.log(np.expm1(max(0.0, pitch_init - self.min_pitch) + 1e-6)), dtype=torch.float32))
        self.theta_raw = nn.Parameter(torch.tensor(angle_init_deg * np.pi / 180.0, dtype=torch.float32))
        self.sigmah_raw = nn.Parameter(torch.tensor(np.log(np.expm1(max(1e-3, sigma_h_init))), dtype=torch.float32))

        gh, gw = gain_grid_hw
        vh, vw = vig_grid_hw
        self.gain_grid = nn.Parameter(torch.zeros(1, 1, gh, gw))
        self.vig_grid = nn.Parameter(torch.zeros(1, 1, vh, vw))

    def set_pitch_angle(self, pitch_px: float, angle_rad: float):
        # initialize raw params from provided pitch/angle
        with torch.no_grad():
            x = max(1e-6, pitch_px - self.min_pitch)
            self.pitch_raw.copy_(torch.tensor(np.log(np.expm1(x)), dtype=torch.float32))
            # theta = tanh(theta_raw) * pi  => theta_raw = atanh(theta/pi)
            t = np.clip(angle_rad / np.pi, -0.999, 0.999)
            self.theta_raw.copy_(torch.tensor(np.arctanh(t), dtype=torch.float32))

    def _constrain(self):
        pitch = F.softplus(self.pitch_raw) + self.min_pitch
        theta = torch.tanh(self.theta_raw) * np.pi
        sigma_h = F.softplus(self.sigmah_raw) + 1e-6
        return pitch, theta, sigma_h

    @staticmethod
    def _rotate(coords, theta):
        c = torch.cos(theta)
        s = torch.sin(theta)
        R = torch.stack([torch.stack([c, -s]), torch.stack([s, c])])
        return coords @ R.T

    def _hex_centers(self, pitch, theta, device):
        # ensure we use host floats for grid span calculations
        pitch_val = float(pitch.detach().cpu().item())
        dx = pitch_val
        dy = pitch_val * np.sqrt(3) / 2.0
        nx = int(np.ceil(self.W / dx)) + 3
        ny = int(np.ceil(self.H / dy)) + 3
        centers = []
        for j in range(-ny, ny + 1):
            y = j * dy
            x_offset = (j % 2) * (dx / 2.0)
            for i in range(-nx, nx + 1):
                x = i * dx + x_offset
                centers.append([x, y])
        C = torch.tensor(centers, dtype=torch.float32, device=device)
        C_rot = self._rotate(C, theta)
        cx = (self.W - 1) / 2.0
        cy = (self.H - 1) / 2.0
        C_img = C_rot + torch.tensor([cx, cy], dtype=torch.float32, device=device)
        mask = (C_img[:, 0] >= -5) & (C_img[:, 0] <= self.W + 5) & (C_img[:, 1] >= -5) & (C_img[:, 1] <= self.H + 5)
        return C_img[mask]

    def _upsample(self, grid_param, out_hw):
        return F.interpolate(grid_param, size=out_hw, mode='bilinear', align_corners=True)

    def _sample_gain(self, gain_field, centers):
        if centers.numel() == 0:
            return torch.zeros(0, device=gain_field.device, dtype=gain_field.dtype)
        gx = (centers[:, 0] / max(1.0, (self.W - 1)) - 0.5) * 2.0
        gy = (centers[:, 1] / max(1.0, (self.H - 1)) - 0.5) * 2.0
        grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)
        vals = F.grid_sample(gain_field, grid, mode='bilinear', padding_mode='border', align_corners=True)
        return vals.view(-1)

    def smoothness_loss(self):
        dx_g = self.gain_grid[:, :, :, 1:] - self.gain_grid[:, :, :, :-1]
        dy_g = self.gain_grid[:, :, 1:, :] - self.gain_grid[:, :, :-1, :]
        dx_v = self.vig_grid[:, :, :, 1:] - self.vig_grid[:, :, :, :-1]
        dy_v = self.vig_grid[:, :, 1:, :] - self.vig_grid[:, :, :-1, :]
        return (dx_g.pow(2).mean() + dy_g.pow(2).mean() + dx_v.pow(2).mean() + dy_v.pow(2).mean())

    def forward(self):
        device = self.X.device
        pitch, theta, sigma_h = self._constrain()
        centers = self._hex_centers(pitch, theta, device)
        gain_field = F.softplus(self._upsample(self.gain_grid, (self.H, self.W))) + 1e-6
        vig_field = F.softplus(self._upsample(self.vig_grid, (self.H, self.W))) + 1e-6
        a_c = self._sample_gain(gain_field, centers)
        h_raw = torch.zeros((self.H, self.W), device=device, dtype=gain_field.dtype)
        if centers.numel() > 0:
            chunk = 128
            for s in range(0, centers.shape[0], chunk):
                e = min(centers.shape[0], s + chunk)
                cx = centers[s:e, 0].view(-1, 1, 1)
                cy = centers[s:e, 1].view(-1, 1, 1)
                dx = self.X.view(1, self.H, self.W) - cx
                dy = self.Y.view(1, self.H, self.W) - cy
                g = torch.exp(-(dx.pow(2) + dy.pow(2)) / (2.0 * (sigma_h ** 2)))
                g = g * a_c[s:e].view(-1, 1, 1)
                h_raw = h_raw + g.sum(dim=0)
        h_raw = h_raw * vig_field[0, 0]
        h = h_raw / (h_raw.mean() + 1e-12)
        return h.view(1, 1, self.H, self.W)

    def render_from_x(self, x_pad: torch.Tensor):
        """Render a synthetic image from hex-sampled x using Gaussian splatting.
        x_pad: (1,1,Hpad,Wpad) in [0,1], same size as this mask's frame (H,W) if constructed with padded dims.
        Returns (1,1,H,W).
        """
        device = self.X.device
        pitch, theta, sigma_h = self._constrain()
        centers = self._hex_centers(pitch, theta, device)
        # upsample gain/vignette
        gain_field = F.softplus(self._upsample(self.gain_grid, (self.H, self.W))) + 1e-6
        a_c = self._sample_gain(gain_field, centers)  # per-core gains
        # sample x at centers via grid_sample
        if centers.numel() == 0:
            R = torch.zeros((1, 1, self.H, self.W), device=device, dtype=x_pad.dtype)
            return R
        gx = (centers[:, 0] / max(1.0, (self.W - 1)) - 0.5) * 2.0
        gy = (centers[:, 1] / max(1.0, (self.H - 1)) - 0.5) * 2.0
        grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)
        x_samp = F.grid_sample(x_pad, grid, mode='bilinear', padding_mode='border', align_corners=True)
        x_samp = x_samp.view(-1)  # [M]
        w_c = a_c * x_samp  # core weights
        # splat via Gaussian sum
        R_raw = torch.zeros((self.H, self.W), device=device, dtype=x_pad.dtype)
        chunk = 128
        for s in range(0, centers.shape[0], chunk):
            e = min(centers.shape[0], s + chunk)
            cx = centers[s:e, 0].view(-1, 1, 1)
            cy = centers[s:e, 1].view(-1, 1, 1)
            dx = self.X.view(1, self.H, self.W) - cx
            dy = self.Y.view(1, self.H, self.W) - cy
            g = torch.exp(-(dx.pow(2) + dy.pow(2)) / (2.0 * (sigma_h ** 2)))
            g = g * w_c[s:e].view(-1, 1, 1)
            R_raw = R_raw + g.sum(dim=0)
        # match overall brightness to x_pad
        x_mean = x_pad.mean()
        R = R_raw / (R_raw.mean() + 1e-12) * (x_mean + 1e-12)
        return R.view(1, 1, self.H, self.W)

parser = argparse.ArgumentParser()
parser.add_argument('--num_iter', type=int, default=1000, help='number of epochs of training')
parser.add_argument('--img_size', type=int, default=[256, 256], help='size of each image dimension')
parser.add_argument('--kernel_size', type=int, default=[31, 31], help='size of blur kernel [height, width]')
parser.add_argument('--data_path', type=str, default="datasets/fibre/", help='path to blurry image')
parser.add_argument('--data_name', type=str, default="00000000_350000.bmp", help='data_name to blurry image')
parser.add_argument('--save_path', type=str, default="results/fibre/", help='path to save results')
parser.add_argument('--new_size', type=int, default=200, help='new_size long side rescale')
parser.add_argument('--save_frequency', type=int, default=100, help='lfrequency to save results')
parser.add_argument('--data_loss', type=str, default='charb', choices=['mse','charb'], help='data fidelity type')
parser.add_argument('--charb_eps', type=float, default=1e-3, help='epsilon for Charbonnier loss')
parser.add_argument('--tv_weight', type=float, default=3e-5, help='initial TV weight')
parser.add_argument('--tv_final_ratio', type=float, default=0.5, help='final TV/initial ratio by end of training')
parser.add_argument('--w_lp', type=float, default=0.4, help='low-pass consistency weight')
parser.add_argument('--lp_sigma', type=float, default=1.0, help='low-pass Gaussian sigma')
parser.add_argument('--w_gradl2', type=float, default=5e-6, help='L2 gradient weight on x')
parser.add_argument('--reg_noise_init', type=float, default=0.003, help='initial DIP input noise std')
parser.add_argument('--reg_noise_final', type=float, default=0.0005, help='final DIP input noise std')
parser.add_argument('--h_warmup_iters', type=int, default=1000, help='iterations to ramp honeycomb strength from 0->1')
parser.add_argument('--eta_kf_ent', type=float, default=1e-3, help='negative entropy weight on k_free to avoid delta')
parser.add_argument('--h_init_weight', type=float, default=0.0, help='initial blend weight for honeycomb mask')
parser.add_argument('--h_final_weight', type=float, default=0.1, help='final blend weight for honeycomb mask')
parser.add_argument('--lambda_hc_unity', type=float, default=1e-3, help='penalty to keep honeycomb close to 1 (reduce grid)')
parser.add_argument('--hc_mask_smooth_sigma', type=float, default=1.0, help='gaussian sigma to smooth honeycomb mask')

# physics + fusion controls
parser.add_argument('--mu_phys', type=float, default=2, help='weight for physics consistency ||k_free - k_phys||^2')
parser.add_argument('--beta_init', type=float, default=0.8, help='initial fusion weight for physics kernel (0..1)')
# honeycomb mask controls
parser.add_argument('--use_honeycomb', action='store_true', default=True, help='enable honeycomb multiplicative mask')
parser.add_argument('--hc_pitch_init', type=float, default=12.0, help='initial pitch (pixels)')
parser.add_argument('--hc_angle_init', type=float, default=0.0, help='initial angle (degrees)')
parser.add_argument('--hc_sigma_init', type=float, default=1.5, help='initial core gaussian sigma')
parser.add_argument('--hc_gain_grid', type=int, default=16, help='gain grid size (square)')
parser.add_argument('--hc_vig_grid', type=int, default=8, help='vignette grid size (square)')
parser.add_argument('--lambda_hc_smooth', type=float, default=1e-3, help='smoothness weight for gain/vignetting fields')
parser.add_argument('--hc_lr', type=float, default=1e-3, help='learning rate for honeycomb mask parameters')
# FFT-based honeycomb init controls
parser.add_argument('--hc_fft_init', action='store_true', default=True, help='init honeycomb pitch/angle from FFT')
parser.add_argument('--hc_fft_topk', type=int, default=12, help='top-K peaks in FFT magnitude')
parser.add_argument('--hc_fft_minrad', type=float, default=0.05, help='min radial fraction to ignore DC (0..0.5)')
parser.add_argument('--hc_fft_maxrad', type=float, default=0.45, help='max radial fraction (0..0.5)')
parser.add_argument('--hc_fft_peaksep', type=int, default=8, help='min peak separation (pixels) in FFT')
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
                glob.glob(os.path.join(opt.data_path, '*.bmp')) +
                glob.glob(os.path.join(opt.data_path, '*.tif'))
                )
print("tyf files_source", files_source)
files_source.sort()

f_blur = None
for f in files_source:
    if opt.data_name in f:
        f_blur = f

if f_blur is None:
    print(" f_blur is None")
    sys.exit(0)

imgname = os.path.basename(f_blur)
imgname = os.path.splitext(imgname)[0]
print("imgname", imgname)

_, imgs = get_image(f_blur, resize_longest_side=opt.new_size)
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

# Fusion weight beta = sigmoid(beta_raw)
beta_init = max(1e-5, min(1 - 1e-5, float(opt.beta_init)))
beta_logit = np.log(beta_init / (1 - beta_init)).astype(np.float32)
beta_raw = nn.Parameter(torch.tensor(beta_logit))

# Honeycomb mask (structured h)
hc_gain_hw = (opt.hc_gain_grid, opt.hc_gain_grid)
hc_vig_hw = (opt.hc_vig_grid, opt.hc_vig_grid)
# Use padded frame for renderer so that conv2d with valid padding yields HxW
honey = HoneycombMask((opt.img_size[0], opt.img_size[1]),
                      pitch_init=opt.hc_pitch_init,
                      angle_init_deg=opt.hc_angle_init,
                      sigma_h_init=opt.hc_sigma_init,
                      gain_grid_hw=hc_gain_hw,
                      vig_grid_hw=hc_vig_hw).type(dtype)

def make_gaussian_kernel_2d(sigma: float, device, dtype_t, max_size=51):
    sigma = max(0.1, float(sigma))
    rad = int(max(1, min(max_size//2, round(3 * sigma))))
    ksize = 2 * rad + 1
    y = torch.arange(-rad, rad + 1, device=device, dtype=dtype_t)
    x = torch.arange(-rad, rad + 1, device=device, dtype=dtype_t)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    k = torch.exp(-(xx**2 + yy**2) / (2.0 * sigma * sigma))
    k = k / (k.sum() + 1e-12)
    return k.view(1, 1, ksize, ksize)

def blur_same(img, kernel):
    kh, kw = kernel.shape[-2], kernel.shape[-1]
    pad_h = kh // 2
    pad_w = kw // 2
    img_pad = F.pad(img, (pad_w, pad_w, pad_h, pad_h), mode='reflect')
    groups = img.shape[1]
    k = kernel.repeat(groups, 1, 1, 1)
    return F.conv2d(img_pad, k, padding=0, groups=groups)

tv_weight0 = float(opt.tv_weight)  # initial TV
tv_loss = TVLoss(tv_loss_weight=1.0)
mse = torch.nn.MSELoss().type(dtype)
lp_kernel = make_gaussian_kernel_2d(opt.lp_sigma, device=y.device, dtype_t=y.dtype).type(dtype)
h_lp_kernel = make_gaussian_kernel_2d(opt.hc_mask_smooth_sigma, device=y.device, dtype_t=y.dtype).type(dtype)

# Optimizer
opt_groups = [
    {'params': net.parameters()},
    {'params': net_kernel.parameters(), 'lr': 1e-4},
    {'params': psf.parameters(), 'lr': 1e-4},
    {'params': [beta_raw], 'lr': 5e-3},
]
if opt.use_honeycomb:
    opt_groups.append({'params': honey.parameters(), 'lr': opt.hc_lr})
optimizer = torch.optim.Adam(opt_groups, lr=LR)
scheduler = MultiStepLR(optimizer, milestones=[700, 800, 900], gamma=0.5)

# Save inputs
net_input_saved = net_input.detach().clone()
net_input_kernel_saved = net_input_kernel.detach().clone()
print("tyf net_input_saved", net_input_saved.shape)

# Optional FFT-based initialization for honeycomb pitch/angle (from observed y)
try:
    if opt.hc_fft_init:
        y_np = torch_to_np(y).squeeze()
        p_est, a_est = estimate_hex_from_fft(
            y_np,
            top_k=opt.hc_fft_topk,
            min_rad_frac=opt.hc_fft_minrad,
            max_rad_frac=opt.hc_fft_maxrad,
            peak_sep=opt.hc_fft_peaksep,
        )
        if p_est is not None and a_est is not None:
            with open(os.path.join(save_path, f'fft_init_{imgname}.txt'), 'w') as f:
                f.write(f"pitch_est={p_est:.4f}, angle_est_deg={a_est*180/np.pi:.2f}\n")
            if opt.use_honeycomb:
                honey.set_pitch_angle(p_est, a_est)
except Exception as _e:
    pass

for step in tqdm(range(num_iter)):
    # schedules
    t = step / max(1, (num_iter - 1))
    reg_std = (1 - t) * opt.reg_noise_init + t * opt.reg_noise_final
    tv_w = tv_weight0 * (1.0 - (1.0 - opt.tv_final_ratio) * t)
    # input regularization
    net_input = net_input_saved + reg_std * torch.zeros(net_input_saved.shape).type_as(net_input_saved.data).normal_()

    scheduler.step(step)
    optimizer.zero_grad()

    # image and kernels
    out_x = net(net_input)
    k_free = net_kernel(net_input_kernel).view(-1, 1, opt.kernel_size[0], opt.kernel_size[1])  # fcn includes Softmax
    k_phys = psf()
    beta = torch.sigmoid(beta_raw.to(out_x.device))
    beta = 0
    k_mix = (1.0 - beta) * k_free + beta * k_phys
    k_mix = k_mix / (k_mix.sum() + 1e-12)

    # render via honeycomb sampling (sampling/re-render), then blur by k
    if opt.use_honeycomb:
        # # compute a soft structural mask for regularization/logging
        h_mask = honey()
        if opt.hc_mask_smooth_sigma > 0:
            h_mask = blur_same(h_mask, h_lp_kernel)
        R = honey.render_from_x(out_x)  # (1,1,Hpad,Wpad)
        # optional smoothing of renderer to reduce residual grid
        if opt.hc_mask_smooth_sigma > 0:
            R = blur_same(R, h_lp_kernel)
        # blend renderer with identity to keep stability
        gamma = min(1.0, (step + 1) / max(1, opt.h_warmup_iters))
        w_h = opt.h_init_weight + (opt.h_final_weight - opt.h_init_weight) * gamma
        w_h = 0
        X_eff = (1.0 - w_h) * out_x + w_h * R
        out_y = nn.functional.conv2d(X_eff, k_mix, padding=0, bias=None)
    else:
        out_y = nn.functional.conv2d(out_x, k_mix, padding=0, bias=None)

    # data fidelity: Charbonnier or MSE
    if opt.data_loss == 'charb':
        resid = out_y - y
        data_loss = torch.sqrt(resid.pow(2) + (opt.charb_eps ** 2)).mean()
    else:
        data_loss = mse(out_y, y)

    # losses: data + TV(schedule)
    total_loss = data_loss + tv_w * tv_loss(out_x)
    # low-pass consistency to suppress ringing
    if opt.w_lp > 0:
        out_y_lp = blur_same(out_y, lp_kernel)
        y_lp = blur_same(y, lp_kernel)
        total_loss = total_loss + opt.w_lp * mse(out_y_lp, y_lp)

    # gradient L2 on x for extra denoise
    if opt.w_gradl2 > 0:
        dx = out_x[:, :, :, 1:] - out_x[:, :, :, :-1]
        dy = out_x[:, :, 1:, :] - out_x[:, :, :-1, :]
        total_loss = total_loss + opt.w_gradl2 * (dx.pow(2).mean() + dy.pow(2).mean())

    if opt.mu_phys > 0:
        total_loss = total_loss + opt.mu_phys * (k_free - k_phys).pow(2).mean()

    # discourage delta-like free kernels
    if opt.eta_kf_ent > 0:
        kf_flat = k_free.view(1, -1)
        neg_ent = (kf_flat * (kf_flat + 1e-12).log()).sum(dim=1).mean()
        total_loss = total_loss + opt.eta_kf_ent * neg_ent

    if opt.use_honeycomb:
        if opt.lambda_hc_smooth > 0:
            total_loss = total_loss + opt.lambda_hc_smooth * honey.smoothness_loss()
        if opt.lambda_hc_unity > 0:
            # keep mask close to 1 to reduce grid imprint
            total_loss = total_loss + opt.lambda_hc_unity * ((h_mask - 1.0).pow(2).mean())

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
        if h_mask is not None:
            h_np = torch_to_np(R).squeeze()
            h_np = (h_np - h_np.min()) / (h_np.max() - h_np.min() + 1e-12)
            h_8 = (h_np * 255).astype(np.uint8)
            scale = max(1, 2)
            h_big = cv2.resize(h_8, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            imsave(os.path.join(save_path, f'h_{imgname}.png'), h_big)

        # log parameters
        s1, s2, a = psf.params()
        # with open(os.path.join(save_path, f'psf_params_{imgname}.txt'), 'a') as f:
        #     f.write(f"iter={step+1}, sigma1={float(s1.item()):.4f}, sigma2={float(s2.item()):.4f}, alpha={float(a.item()):.4f}, beta={float(beta.item()):.4f}\n")
        if opt.use_honeycomb:
            pitch, theta, sigma_h = honey._constrain()
            with open(os.path.join(save_path, f'honeycomb_{imgname}.txt'), 'a') as f:
                f.write(f"iter={step+1}, pitch={float(pitch.item()):.4f}, angle_deg={float((theta.item()*180/np.pi)):.2f}, sigma_h={float(sigma_h.item()):.4f}\n")

        # # log current physics params and beta
        # s1, s2, a = psf.params()
        # with open(os.path.join(save_path, f'psf_params_{imgname}.txt'), 'a') as f:
        #     f.write(f"iter={step+1}, sigma1={float(s1.item()):.4f}, sigma2={float(s2.item()):.4f}, alpha={float(a.item()):.4f}, beta={float(beta.item()):.4f}\n")
