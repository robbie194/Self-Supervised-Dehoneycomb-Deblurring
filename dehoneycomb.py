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


def save_radial_curve_plot(profile: np.ndarray,
                           out_path: str,
                           rmin: int,
                           rmax: int,
                           peak_r: Optional[int] = None) -> None:
    """Save a near-square radial profile plot using OpenCV."""
    canvas = np.full((720, 720, 3), 255, dtype=np.uint8)
    left, right = 70, 30
    top, bottom = 40, 70
    w = canvas.shape[1] - left - right
    h = canvas.shape[0] - top - bottom

    prof = profile.astype(np.float32)
    pmin, pmax = float(np.min(prof)), float(np.max(prof))
    if pmax - pmin < 1e-8:
        pmax = pmin + 1e-8

    xs = np.arange(len(prof), dtype=np.float32)
    x_scale = (w - 1) / max(1, len(prof) - 1)
    ys = (prof - pmin) / (pmax - pmin)
    ys = top + (h - 1) - ys * (h - 1)
    xs = left + xs * x_scale
    pts = np.stack([xs, ys], axis=1).astype(np.int32)

    # Axes
    cv2.rectangle(canvas, (left, top), (left + w, top + h), (220, 220, 220), 1)
    cv2.line(canvas, (left, top + h), (left + w, top + h), (0, 0, 0), 1)
    cv2.line(canvas, (left, top), (left, top + h), (0, 0, 0), 1)

    # Curve
    cv2.polylines(canvas, [pts], False, (30, 30, 200), 2, lineType=cv2.LINE_AA)

    # Mark rmin/rmax region
    rmin_x = int(left + np.clip(rmin, 0, len(prof) - 1) * x_scale)
    rmax_x = int(left + np.clip(rmax, 0, len(prof) - 1) * x_scale)
    cv2.line(canvas, (rmin_x, top), (rmin_x, top + h), (0, 180, 0), 1)
    cv2.line(canvas, (rmax_x, top), (rmax_x, top + h), (0, 180, 0), 1)

    if peak_r is not None and 0 <= peak_r < len(prof):
        peak_x = int(left + peak_r * x_scale)
        peak_y = int(top + (h - 1) - ((prof[peak_r] - pmin) / (pmax - pmin)) * (h - 1))
        cv2.circle(canvas, (peak_x, peak_y), 4, (0, 0, 255), -1, lineType=cv2.LINE_AA)
        cv2.line(canvas, (peak_x, top), (peak_x, top + h), (0, 0, 255), 1)
        cv2.putText(canvas, f"peak r={peak_r}", (peak_x + 8, max(top + 20, peak_y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1, cv2.LINE_AA)

    cv2.putText(canvas, "Radial Mean Curve of FFT(log amplitude)", (70, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(canvas, "radius (pixel)", (left + w // 2 - 60, canvas.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(canvas, "mean", (10, top + h // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, canvas)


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Unsupervised single-image dehoneycomb via adaptive spectral masking.")
    parser.add_argument('--data_path', type=str, default='datasets/fibre/', help='path to blurry image')
    parser.add_argument('--image', type=str, default='Image_20251130053749926_crop_1.png',
                        help='Path to honeycomb raw image (grayscale or RGB).')
    parser.add_argument('--outdir', type=str, default='results/fibre_dehoney', help='output directory')
    parser.add_argument('--rmin_frac', type=float, default=0.05, help='min radius fraction for ring search')
    parser.add_argument('--rmax_frac', type=float, default=0.45, help='max radius fraction for ring search')
    parser.add_argument('--fc_scale', type=float, default=0.4, help='fc = fc_scale * fcomb')
    parser.add_argument('--mask_sigma', type=float, default=10.0, help='Gaussian std for soft mask')
    parser.add_argument('--baseline_sigma', type=float, default=15.0, help='radial baseline smooth sigma')
    args = parser.parse_args()

    ensure_dir(args.outdir)

    img_gray = read_gray(args.data_path + args.image)
    out, mag, mask = dehoneycomb_fft(
        img_gray,
        rmin_frac=args.rmin_frac,
        rmax_frac=args.rmax_frac,
        fc_scale=args.fc_scale,
        mask_sigma=args.mask_sigma,
        baseline_sigma=args.baseline_sigma,
    )

    cv2.imwrite(os.path.join(args.outdir, 'input.png'), to_uint8(img_gray))
    cv2.imwrite(os.path.join(args.outdir, 'fft_mag.png'), to_uint8(np.log1p(mag)))
    cv2.imwrite(os.path.join(args.outdir, 'mask.png'), to_uint8(mask))
    cv2.imwrite(os.path.join(args.outdir, 'dehoneycomb.png'), to_uint8(out))

    # Save radial curve for radius inspection.
    fft_log = np.log1p(mag).astype(np.float32)
    prof_raw = radial_profile(fft_log)
    prof_smooth = smooth_1d(prof_raw, sigma=2.5)
    rmin = max(2, int(args.rmin_frac * min(img_gray.shape[0], img_gray.shape[1])))
    rmax = min(int(args.rmax_frac * min(img_gray.shape[0], img_gray.shape[1])), len(prof_smooth) - 1)
    seg = prof_smooth[rmin:rmax + 1] if rmax >= rmin else np.array([], dtype=np.float32)
    peak_r = int(rmin + np.argmax(seg)) if seg.size > 0 else None
    np.save(os.path.join(args.outdir, 'radial_profile.npy'), prof_smooth.astype(np.float32))
    save_radial_curve_plot(prof_smooth, os.path.join(args.outdir, 'radial_profile.png'),
                           rmin=rmin, rmax=rmax, peak_r=peak_r)
    print(f"Saved results to {args.outdir}")


if __name__ == '__main__':
    main()
