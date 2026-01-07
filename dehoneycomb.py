import argparse
import os
from typing import List, Optional, Tuple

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
    prof = sum_r / cnt_r
    return prof.astype(np.float32)


def estimate_honeycomb_radius(mag: np.ndarray,
                              rmin_frac: float = 0.05,
                              rmax_frac: float = 0.45) -> Optional[float]:
    H, W = mag.shape
    rmin = int(rmin_frac * min(H, W))
    rmax = int(rmax_frac * min(H, W))
    prof = radial_profile(np.log1p(mag))
    prof = smooth_1d(prof, sigma=2.5)
    if rmax <= rmin + 3 or rmax >= prof.size:
        return None
    seg = prof[rmin:rmax]
    if seg.size == 0:
        return None
    k = int(np.argmax(seg))
    return float(rmin + k)


def build_notch_mask(shape_hw: Tuple[int, int],
                     radii: List[float],
                     sigma: float) -> np.ndarray:
    H, W = shape_hw
    cy, cx = H // 2, W // 2
    yy, xx = np.ogrid[:H, :W]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    mask = np.ones((H, W), dtype=np.float32)
    for r0 in radii:
        if r0 is None:
            continue
        sig = max(1.0, float(sigma))
        notch = 1.0 - np.exp(-0.5 * ((rr - float(r0)) / sig) ** 2)
        mask *= notch
    return mask.astype(np.float32)


def dehoneycomb_fft(img_gray: np.ndarray,
                    rmin_frac: float = 0.05,
                    rmax_frac: float = 0.45,
                    notch_width_frac: float = 0.07,
                    add_harmonic: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = normalize01(img_gray)
    H, W = x.shape
    F = np.fft.fftshift(np.fft.fft2(x))
    mag = np.abs(F)

    r0 = estimate_honeycomb_radius(mag, rmin_frac=rmin_frac, rmax_frac=rmax_frac)
    if r0 is None:
        return x, mag, np.ones_like(x, dtype=np.float32)

    sigma = max(2.0, float(notch_width_frac * r0))
    radii = [r0]
    if add_harmonic and (2.0 * r0) < (rmax_frac * min(H, W)):
        radii.append(2.0 * r0)

    mask = build_notch_mask((H, W), radii=radii, sigma=sigma)
    Ff = F * mask
    x_f = np.fft.ifft2(np.fft.ifftshift(Ff))
    out = np.real(x_f).astype(np.float32)
    out = normalize01(out)
    return out, mag, mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Unsupervised single-image dehoneycomb via FFT notch filtering.")
    parser.add_argument('--data_path', type=str, default='datasets/fibre/', help='path to blurry image')
    parser.add_argument('--image', type=str, default='Image_20251130053749926_crop_1.png',
                        help='Path to honeycomb raw image (grayscale or RGB).')
    parser.add_argument('--outdir', type=str, default='results/fibre_dehoney', help='output directory')
    parser.add_argument('--rmin_frac', type=float, default=0.05, help='min radius fraction for ring search')
    parser.add_argument('--rmax_frac', type=float, default=0.45, help='max radius fraction for ring search')
    parser.add_argument('--notch_width_frac', type=float, default=0.07, help='notch width as fraction of ring radius')
    parser.add_argument('--no_harmonic', action='store_true', help='disable 2nd harmonic notch')
    args = parser.parse_args()

    ensure_dir(args.outdir)

    img_gray = read_gray(args.data_path + args.image)
    out, mag, mask = dehoneycomb_fft(
        img_gray,
        rmin_frac=args.rmin_frac,
        rmax_frac=args.rmax_frac,
        notch_width_frac=args.notch_width_frac,
        add_harmonic=(not args.no_harmonic),
    )

    cv2.imwrite(os.path.join(args.outdir, 'input.png'), to_uint8(img_gray))
    cv2.imwrite(os.path.join(args.outdir, 'fft_mag.png'), to_uint8(np.log1p(mag)))
    cv2.imwrite(os.path.join(args.outdir, 'notch_mask.png'), to_uint8(mask))
    cv2.imwrite(os.path.join(args.outdir, 'dehoneycomb.png'), to_uint8(out))
    print(f"Saved results to {args.outdir}")


if __name__ == '__main__':
    main()
