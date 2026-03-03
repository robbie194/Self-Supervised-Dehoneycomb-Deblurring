import argparse
import os
from typing import Tuple

import cv2
import numpy as np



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
    vmax = x.max()
    if vmax > 1e-8:
        x = x / vmax
    return x


def to_uint8(x: np.ndarray) -> np.ndarray:
    return (normalize01(x) * 255.0).clip(0, 255).astype(np.uint8)


def radial_profile(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2).astype(np.int32)
    rmax = rr.max() + 1
    sm = np.bincount(rr.ravel(), weights=arr.ravel(), minlength=rmax)
    ct = np.bincount(rr.ravel(), minlength=rmax)
    ct = np.maximum(ct, 1)
    return (sm / ct).astype(np.float32)


def smooth_1d(x: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return x
    k = int(max(1, round(3 * sigma)))
    t = np.arange(-k, k + 1, dtype=np.float32)
    g = np.exp(-(t ** 2) / (2.0 * sigma * sigma))
    g /= (g.sum() + 1e-8)
    return np.convolve(x, g, mode="same")


def build_bright_notch_mask(
    img_gray: np.ndarray,
    rmin_frac: float = 0.03,
    rmax_frac: float = 0.48,
    peak_sigma_thresh: float = 2.0,
    ring_sigma_thresh: float = 1.0,
    notch_radius: int = 3,
    ring_width: int = 6,
    extra_dilate: int = 1,
    keep_dc_radius: int = 6,
    smooth_mask_sigma: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Return:
      mask:      [H,W], 0 for bright peaks/rings, 1 elsewhere
      fft_log:   log amplitude for debug
      peak_map:  detected bright-point map (0/1)
      ring_map:  detected bright-ring map (0/1)
    """
    x = normalize01(img_gray)
    h, w = x.shape
    cy, cx = h // 2, w // 2

    f = np.fft.fftshift(np.fft.fft2(x))
    fft_log = np.log1p(np.abs(f)).astype(np.float32)

    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmin = max(2, int(rmin_frac * min(h, w)))
    rmax = min(int(rmax_frac * min(h, w)), int(rr.max()) - 1)
    band = (rr >= rmin) & (rr <= rmax)

    # Point/arc enhancement by radial whitening
    prof = radial_profile(fft_log)
    base = smooth_1d(prof, sigma=8.0)
    rr_i = rr.astype(np.int32).clip(0, len(base) - 1)
    white = fft_log - base[rr_i]

    vals = white[band]
    mu = float(vals.mean()) if vals.size > 0 else 0.0
    sd = float(vals.std()) + 1e-8
    peak_thr = mu + peak_sigma_thresh * sd
    peak_map = (white >= peak_thr) & band

    # small blobs around bright points
    if notch_radius > 0:
        kr = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * notch_radius + 1, 2 * notch_radius + 1)
        )
        peak_map = cv2.dilate(peak_map.astype(np.uint8), kr) > 0

    # Ring detection from radial profile
    prof_band = prof.copy()
    prof_band[:rmin] = prof_band[:rmin].min() if rmin > 0 else prof_band[0]
    if rmax + 1 < len(prof_band):
        prof_band[rmax + 1:] = prof_band[rmax]
    p_mu = float(prof_band[rmin:rmax + 1].mean())
    p_sd = float(prof_band[rmin:rmax + 1].std()) + 1e-8
    ring_thr = p_mu + ring_sigma_thresh * p_sd
    print("ring_thr", ring_thr)

    ring_map = np.zeros((h, w), dtype=np.uint8)
    ring_r = np.where(prof_band >= ring_thr)[0]
    half_w = max(1, ring_width // 2)
    for r0 in ring_r:
        if r0 < rmin or r0 > rmax:
            continue
        ring_map = np.logical_or(ring_map, np.abs(rr - float(r0)) <= half_w)
    ring_map = ring_map.astype(np.uint8)
    ring_map = np.logical_and(ring_map > 0, band)

    # Union of peak and ring suppression
    suppress = np.logical_or(peak_map, ring_map)
    if extra_dilate > 0:
        kd = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * extra_dilate + 1, 2 * extra_dilate + 1)
        )
        suppress = cv2.dilate(suppress.astype(np.uint8), kd) > 0

    # Keep DC neighborhood
    dc_keep = rr <= keep_dc_radius
    suppress = np.logical_and(suppress, ~dc_keep)

    mask = np.ones((h, w), dtype=np.float32)
    mask[suppress] = 0.0

    if smooth_mask_sigma > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=smooth_mask_sigma, sigmaY=smooth_mask_sigma)
        mask = np.clip(mask, 0.0, 1.0)

    return mask, fft_log, peak_map.astype(np.uint8), ring_map.astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FFT notch mask: bright peaks/rings -> 0, others -> 1.")
    parser.add_argument('--data_path', type=str, default='datasets/fibre/',
                        help='folder of input image (same as SR_model)')
    parser.add_argument('--image', type=str,
                        default='Image_20251130053749926_crop_4.png',
                        help='image filename (same as SR_model)')

    parser.add_argument("--outdir", type=str, default="results/fft_notch_mask", help="Output directory.")
    parser.add_argument("--rmin_frac", type=float, default=0.03)
    parser.add_argument("--rmax_frac", type=float, default=0.58)
    parser.add_argument("--peak_sigma_thresh", type=float, default=2.0)

    parser.add_argument("--ring_sigma_thresh", type=float, default=2.2)
    parser.add_argument("--notch_radius", type=int, default=3)
    parser.add_argument("--ring_width", type=int, default=1)
    parser.add_argument("--extra_dilate", type=int, default=0)
    parser.add_argument("--keep_dc_radius", type=int, default=6)
    parser.add_argument("--smooth_mask_sigma", type=float, default=0.0)
    args = parser.parse_args()

    ensure_dir(args.outdir)
    img = read_gray(args.data_path + args.image)

    mask, fft_log, peak_map, ring_map = build_bright_notch_mask(
        img_gray=img,
        rmin_frac=args.rmin_frac,
        rmax_frac=args.rmax_frac,
        peak_sigma_thresh=args.peak_sigma_thresh,
        ring_sigma_thresh=args.ring_sigma_thresh,
        notch_radius=args.notch_radius,
        ring_width=args.ring_width,
        extra_dilate=args.extra_dilate,
        keep_dc_radius=args.keep_dc_radius,
        smooth_mask_sigma=args.smooth_mask_sigma,
    )

    # Apply mask in frequency domain and reconstruct in spatial domain.
    img_n = normalize01(img)
    f = np.fft.fftshift(np.fft.fft2(img_n))
    f_masked = f * mask
    fft_log_masked = np.log1p(np.abs(f_masked)).astype(np.float32)
    img_rec = np.fft.ifft2(np.fft.ifftshift(f_masked))
    img_rec = np.real(img_rec).astype(np.float32)
    img_rec = normalize01(img_rec)
    stem = os.path.splitext(os.path.basename(args.image))[0]

    # 1D radial profile for easy ring-radius inspection
    prof = radial_profile(fft_log)
    h, w = fft_log.shape
    rmin = max(2, int(args.rmin_frac * min(h, w)))
    rmax = min(int(args.rmax_frac * min(h, w)), len(prof) - 1)
    prof_smooth = smooth_1d(prof, sigma=2.5)
    band = prof_smooth[rmin:rmax + 1]
    ring_thr = float(band.mean() + args.ring_sigma_thresh * (band.std() + 1e-8)) if band.size > 0 else 0.0
    ring_r = np.where(prof_smooth >= ring_thr)[0]
    ring_r = ring_r[(ring_r >= rmin) & (ring_r <= rmax)]

    # Save profile data and plot
    radius = np.arange(len(prof), dtype=np.float32)
    np.save(os.path.join(args.outdir, f"{stem}_radial_radius.npy"), radius)
    np.save(os.path.join(args.outdir, f"{stem}_radial_profile.npy"), prof_smooth.astype(np.float32))
    csv_path = os.path.join(args.outdir, f"{stem}_radial_profile.csv")
    with open(csv_path, "w", encoding="utf-8") as fcsv:
        fcsv.write("radius,radial_mean\n")
        for r, v in zip(radius, prof_smooth):
            fcsv.write(f"{int(r)},{float(v):.8f}\n")

    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 4))
        plt.plot(radius, prof_smooth, linewidth=1.5, label="radial mean")
        plt.axvline(rmin, linestyle="--", linewidth=1.0, label="rmin")
        plt.axvline(rmax, linestyle="--", linewidth=1.0, label="rmax")
        plt.axhline(ring_thr, linestyle=":", linewidth=1.0, label="ring thr")
        if ring_r.size > 0:
            plt.scatter(ring_r, prof_smooth[ring_r], s=10, label="ring radii")
        plt.xlabel("radius (pixel)")
        plt.ylabel("radial average of log FFT")
        plt.title("Radial Profile for Bright Ring Detection")
        plt.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(os.path.join(args.outdir, f"{stem}_radial_profile.png"), dpi=140)
        plt.close()
    except Exception as e:
        print(f"[Warn] Failed to save profile plot: {e}")

    cv2.imwrite(os.path.join(args.outdir, f"{stem}_input.png"), to_uint8(img))
    cv2.imwrite(os.path.join(args.outdir, f"{stem}_fft_log.png"), to_uint8(fft_log))
    cv2.imwrite(os.path.join(args.outdir, f"{stem}_fft_log_masked.png"), to_uint8(fft_log_masked))
    cv2.imwrite(os.path.join(args.outdir, f"{stem}_peak_map.png"), (peak_map * 255).astype(np.uint8))
    cv2.imwrite(os.path.join(args.outdir, f"{stem}_ring_map.png"), (ring_map * 255).astype(np.uint8))
    cv2.imwrite(os.path.join(args.outdir, f"{stem}_mask.png"), (mask * 255).astype(np.uint8))
    cv2.imwrite(os.path.join(args.outdir, f"{stem}_recon.png"), to_uint8(img_rec))
    np.save(os.path.join(args.outdir, f"{stem}_mask.npy"), mask.astype(np.float32))
    np.save(os.path.join(args.outdir, f"{stem}_recon.npy"), img_rec.astype(np.float32))
    print(f"Saved mask and debug maps to {args.outdir}")


if __name__ == "__main__":
    main()
