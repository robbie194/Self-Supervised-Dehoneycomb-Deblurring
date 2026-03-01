import argparse
import os
from typing import Optional, Tuple

import numpy as np
import cv2


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def read_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img.astype(np.float32)


def normalize01(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    x = x - x.min()
    m = x.max()
    if m > 1e-8:
        x = x / m
    return x


def to_uint8(x: np.ndarray) -> np.ndarray:
    return (normalize01(x) * 255.0).clip(0, 255).astype(np.uint8)


def smooth_1d(x: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    if sigma <= 0:
        return x
    radius = int(max(1, round(3 * sigma)))
    t = np.arange(-radius, radius + 1, dtype=np.float32)
    g = np.exp(-(t ** 2) / (2.0 * sigma * sigma))
    g = g / (g.sum() + 1e-8)
    return np.convolve(x, g, mode="same")


def radial_profile(mag: np.ndarray) -> np.ndarray:
    H, W = mag.shape
    cy, cx = H // 2, W // 2
    yy, xx = np.ogrid[:H, :W]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rb = rr.astype(np.int32)
    rmax = rb.max() + 1
    sum_r = np.bincount(rb.ravel(), weights=mag.ravel(), minlength=rmax)
    cnt_r = np.bincount(rb.ravel(), minlength=rmax)
    cnt_r = np.maximum(cnt_r, 1)
    return (sum_r / cnt_r).astype(np.float32)


def estimate_fcomb(P: np.ndarray,
                   rmin_frac: float = 0.05,
                   rmax_frac: float = 0.45,
                   baseline_sigma: float = 15.0) -> Optional[float]:
    """Estimate honeycomb frequency radius from radial average of log-spectrum."""
    H, W = P.shape
    rmin = max(2, int(rmin_frac * min(H, W)))
    rmax = int(rmax_frac * min(H, W))
    prof = radial_profile(P)
    prof = smooth_1d(prof, sigma=2.5)
    if baseline_sigma > 0:
        base = smooth_1d(prof, sigma=baseline_sigma)
        prof = prof - base
    if rmax <= rmin + 3 or rmax >= prof.size:
        return None
    seg = prof[rmin:rmax]
    if seg.size == 0:
        return None
    k = int(np.argmax(seg))
    return float(rmin + k)


def build_soft_lowpass(shape_hw: Tuple[int, int],
                       fc: float,
                       sigma: float = 10.0) -> np.ndarray:
    """Binary low-pass disk smoothed by Gaussian  (soft spectral mask)."""
    H, W = shape_hw
    cy, cx = H // 2, W // 2
    yy, xx = np.ogrid[:H, :W]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    mask = (rr <= float(fc)).astype(np.float32)
    sig = max(1.0, float(sigma))
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sig, sigmaY=sig)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def dehoneycomb_fft(img_gray: np.ndarray,
                    rmin_frac: float = 0.05,
                    rmax_frac: float = 0.45,
                    fc_scale: float = 0.4,
                    mask_sigma: float = 10.0,
                    baseline_sigma: float = 15.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Adaptive spectral masking based on radial ring detection (Maneas et al.)."""
    x = normalize01(img_gray)
    H, W = x.shape

    F = np.fft.fftshift(np.fft.fft2(x))
    mag = np.abs(F)
    wy = np.hanning(H).astype(np.float32)
    wx = np.hanning(W).astype(np.float32)
    window = np.outer(wy, wx)
    F_est = np.fft.fftshift(np.fft.fft2(x * window))
    P = np.log1p(np.abs(F_est)).astype(np.float32)

    fcomb = estimate_fcomb(P,
                           rmin_frac=rmin_frac,
                           rmax_frac=rmax_frac,
                           baseline_sigma=baseline_sigma)
    if fcomb is None:
        mask = np.ones((H, W), dtype=np.float32)
        return x, mag, mask

    fc = float(fc_scale) * float(fcomb)
    fc = max(2.0, min(fc, 0.5 * min(H, W) - 1.0))
    mask = build_soft_lowpass((H, W), fc=fc, sigma=mask_sigma)
    Ff = F * mask
    x_f = np.fft.ifft2(np.fft.ifftshift(Ff))
    out = np.real(x_f).astype(np.float32)
    out = normalize01(out)
    return out, mag, mask


def list_images(data_dir: str) -> list:
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    files = [f for f in os.listdir(data_dir) if f.lower().endswith(exts)]
    files.sort()
    return [os.path.join(data_dir, f) for f in files]


def process_one(img_path: str, outdir: str, args: argparse.Namespace) -> None:
    img_gray = read_gray(img_path)
    out, mag, mask = dehoneycomb_fft(
        img_gray,
        rmin_frac=args.rmin_frac,
        rmax_frac=args.rmax_frac,
        fc_scale=args.fc_scale,
        mask_sigma=args.mask_sigma,
        baseline_sigma=args.baseline_sigma,
    )

    stem = os.path.splitext(os.path.basename(img_path))[0]
    cv2.imwrite(os.path.join(outdir, f'{stem}_input.png'), to_uint8(img_gray))
    cv2.imwrite(os.path.join(outdir, f'{stem}_fft_mag.png'), to_uint8(np.log1p(mag)))
    cv2.imwrite(os.path.join(outdir, f'{stem}_mask.png'), to_uint8(mask))
    cv2.imwrite(os.path.join(outdir, f'{stem}_dehoneycomb.png'), to_uint8(out))
    print(f"Saved results for {stem} to {outdir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unsupervised dehoneycomb via adaptive spectral masking.")
    parser.add_argument('--data_path', type=str, default='data',
                        help='input image folder')
    parser.add_argument('--image', type=str, default='',
                        help='image filename (empty -> process all images)')
    parser.add_argument('--outdir', type=str, default='./fft/output_fft', help='output directory')
    parser.add_argument('--rmin_frac', type=float, default=0.05, help='min radius fraction for ring search')
    parser.add_argument('--rmax_frac', type=float, default=0.45, help='max radius fraction for ring search')
    parser.add_argument('--fc_scale', type=float, default=0.4, help='fc = fc_scale * fcomb')
    parser.add_argument('--mask_sigma', type=float, default=10.0, help='Gaussian std for soft mask')
    parser.add_argument('--baseline_sigma', type=float, default=15.0, help='radial baseline smooth sigma')
    args = parser.parse_args()

    ensure_dir(args.outdir)

    if args.image:
        img_paths = [os.path.join(args.data_path, args.image)]
    else:
        img_paths = list_images(args.data_path)
    if not img_paths:
        raise FileNotFoundError(f"No image files found in {args.data_path}")

    for img_path in img_paths:
        process_one(img_path, args.outdir, args)


if __name__ == '__main__':
    main()
