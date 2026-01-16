import argparse
import os
from typing import Tuple

import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator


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


def pick_image(data_dir: str, name: str) -> str:
    if name:
        return os.path.join(data_dir, name)
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    files = [f for f in os.listdir(data_dir) if f.lower().endswith(exts)]
    if not files:
        raise FileNotFoundError(f"No image files found in {data_dir}")
    files.sort()
    return os.path.join(data_dir, files[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Dehoneycomb via triangle interpolation (LinearNDInterpolator).")
    parser.add_argument("--data_dir", type=str,
                        default="data",
                        help="input image folder")
    parser.add_argument("--image", type=str, default="",
                        help="image filename (empty -> first image in folder)")
    parser.add_argument("--outdir", type=str, default="output",
                        help="output directory")
    parser.add_argument("--blur_sigma", type=float, default=1.0,
                        help="Gaussian blur sigma for peak detection")
    parser.add_argument("--min_dist", type=int, default=7,
                        help="minimum peak distance (pixels)")
    parser.add_argument("--peak_percentile", type=float, default=80.0,
                        help="peak threshold percentile")
    parser.add_argument("--sample_on_blur", action="store_true",
                        help="sample values from blurred image (default: original)")
    args = parser.parse_args()

    ensure_dir(args.outdir)
    img_path = pick_image(args.data_dir, args.image)
    img = read_gray(img_path)
    # img = normalize01(img)

    img_blur = cv2.GaussianBlur(img, (0, 0), sigmaX=args.blur_sigma, sigmaY=args.blur_sigma)
    pts = detect_peaks(img_blur, min_dist=args.min_dist, peak_percentile=args.peak_percentile)
    if pts.shape[0] < 3:
        out = img.copy()
    else:
        ys = pts[:, 1].round().astype(np.int32)
        xs = pts[:, 0].round().astype(np.int32)
        ys = np.clip(ys, 0, img.shape[0] - 1)
        xs = np.clip(xs, 0, img.shape[1] - 1)
        if args.sample_on_blur:
            vals = img_blur[ys, xs]
        else:
            vals = img[ys, xs]
        out = triangulate_interpolate(img.shape, pts, vals)
        # out = normalize01(out)

    stem = os.path.splitext(os.path.basename(img_path))[0]
    out_path = os.path.join(args.outdir, f"{stem}_dehoney_inter.png")
    vis_path = os.path.join(args.outdir, f"{stem}_points.png")
    cv2.imwrite(out_path, to_uint8(out))
    cv2.imwrite(vis_path, draw_points(img, pts))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
