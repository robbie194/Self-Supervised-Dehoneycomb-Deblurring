import argparse
import os
from typing import Tuple

import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

import SR_model as SR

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


def detect_peaks(img: np.ndarray,
                 min_dist: int = 7,
                 peak_percentile: float = 80.0) -> np.ndarray:
    k = max(3, int(min_dist) * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dil = cv2.dilate(img, kernel)
    thr = np.percentile(img, peak_percentile)
    local = (img >= dil - 1e-6) & (img >= thr)
    ys, xs = np.where(local)
    if ys.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    return np.stack([xs, ys], axis=1).astype(np.float32)


def triangulate_interpolate(shape_hw: Tuple[int, int],
                            points_xy: np.ndarray,
                            values: np.ndarray) -> np.ndarray:
    h, w = shape_hw
    if points_xy.shape[0] < 3:
        return np.zeros((h, w), dtype=np.float32)

    grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
    interp = LinearNDInterpolator(points_xy, values, fill_value=np.nan)
    out = interp(grid_x, grid_y)
    if np.isnan(out).any():
        nn = NearestNDInterpolator(points_xy, values)
        out_nn = nn(grid_x, grid_y)
        out = np.where(np.isnan(out), out_nn, out)
    return out.astype(np.float32)


def draw_points(img_gray: np.ndarray, points_xy: np.ndarray, radius: int = 2) -> np.ndarray:
    vis = cv2.cvtColor(to_uint8(img_gray), cv2.COLOR_GRAY2BGR)
    for x, y in points_xy.astype(np.int32):
        cv2.circle(vis, (int(x), int(y)), radius, (0, 0, 255), -1, lineType=cv2.LINE_AA)
    return vis


def list_images(data_dir: str) -> list:
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    files = [f for f in os.listdir(data_dir) if f.lower().endswith(exts)]
    files.sort()
    return [os.path.join(data_dir, f) for f in files]


def process_one(args,
                img_path: str,
                outdir: str,
                blur_sigma: float,
                min_dist: int,
                peak_percentile: float,
                sample_on_blur: bool) -> None:
    img = read_gray(img_path)
    # img = normalize01(img)

    _, points_xy, pitch, angle, debug = SR.detect_points_xy(args, img, outdir)

    img_blur = cv2.GaussianBlur(img, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    # pts = detect_peaks(img_blur, min_dist=min_dist, peak_percentile=peak_percentile)
    pts = points_xy
    if pts.shape[0] < 3:
        out = img.copy()
    else:
        ys = pts[:, 1].round().astype(np.int32)
        xs = pts[:, 0].round().astype(np.int32)
        ys = np.clip(ys, 0, img.shape[0] - 1)
        xs = np.clip(xs, 0, img.shape[1] - 1)
        if sample_on_blur:
            vals = img_blur[ys, xs]
        else:
            vals = img[ys, xs]
        out = triangulate_interpolate(img.shape, pts, vals)
        # out = normalize01(out)

    stem = os.path.splitext(os.path.basename(img_path))[0]
    out_path = os.path.join(outdir, f"{stem}_dehoney_inter.png")
    vis_path = os.path.join(outdir, f"{stem}_points.png")
    cv2.imwrite(out_path, to_uint8(out))
    cv2.imwrite(vis_path, draw_points(img, pts))
    print(f"Saved: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Dehoneycomb via triangle interpolation (LinearNDInterpolator).")
    parser.add_argument("--data_dir", type=str,
                        default="../data",
                        help="input image folder")
    parser.add_argument("--image", type=str, default="",
                        help="image filename (empty -> first image in folder)")
    parser.add_argument("--outdir", type=str, default="output_inter",
                        help="output directory")
    parser.add_argument("--blur_sigma", type=float, default=1.0,
                        help="Gaussian blur sigma for peak detection")
    parser.add_argument("--min_dist", type=int, default=7,
                        help="minimum peak distance (pixels)")
    parser.add_argument("--peak_percentile", type=float, default=80.0,
                        help="peak threshold percentile")
    parser.add_argument("--sample_on_blur", action="store_true",
                        help="sample values from blurred image (default: original)")

    # Detection mode and FFT params
    parser.add_argument("--detect_mode", type=str, default="fft", choices=["fft", "spatial"],
                        help="Use frequency-domain lattice detection (fft) or local-spatial peaks (spatial)")
    parser.add_argument("--fft_topk", type=int, default=12, help="Top-K FFT peaks to consider")
    parser.add_argument("--fft_minrad_frac", type=float, default=0.05, help="Min radius fraction for FFT annulus mask")
    parser.add_argument("--fft_maxrad_frac", type=float, default=0.45, help="Max radius fraction for FFT annulus mask")
    parser.add_argument("--fft_peak_sep", type=int, default=8, help="Minimum pixel separation between FFT peaks")
    parser.add_argument("--offset_steps", type=int, default=20, help="Grid search steps for lattice offset optimization")

    args = parser.parse_args()

    ensure_dir(args.outdir)
    if args.image:
        img_paths = [os.path.join(args.data_dir, args.image)]
    else:
        img_paths = list_images(args.data_dir)
    if not img_paths:
        raise FileNotFoundError(f"No image files found in {args.data_dir}")

    for img_path in img_paths:
        process_one(
            args,
            img_path,
            args.outdir,
            blur_sigma=args.blur_sigma,
            min_dist=args.min_dist,
            peak_percentile=args.peak_percentile,
            sample_on_blur=args.sample_on_blur,
        )


if __name__ == "__main__":
    main()
