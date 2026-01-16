#!/usr/bin/env python3
"""
Standalone crop utility.

Reads an image (default: datasets/fibre/Image_20251130043828722.bmp),
crops patches centered at the given coordinates, and saves crops to the
same directory as the image (or a user-specified output directory).

Usage examples:

1) Inline centers (semicolon-separated):
   python crop_image.py \
     --image datasets/fibre/Image_20251130043828722.bmp \
     --centers "120,80; 300,200; 50.5,50.5" \
     --patch_size 41 --prefix core --as_gray

2) From a text/CSV file (one pair per line: "x y" or "x,y"):
   python crop_image.py \
     --image datasets/fibre/Image_20251130043828722.bmp \
     --centers_file coords.txt \
     --patch_size 41
"""

import argparse
import os
from typing import Iterable, List, Tuple

import cv2
import numpy as np
import os
import cv2
import numpy as np
import tifffile


def read_image_any(path: str, as_gray: bool = False) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()

    # ✅ tiff 用 tifffile，最稳
    if ext in [".tif", ".tiff"]:
        img = tifffile.imread(path)

        # 多页情况：取第 1 页
        # (N,H,W) -> (H,W)
        if img.ndim == 3 and img.shape[0] < 10 and img.shape[1] > 100 and img.shape[2] > 100:
            img = img[0]

        # 有些 tiff 是 (C,H,W)，转成 (H,W,C)
        if img.ndim == 3 and img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):
            img = np.transpose(img, (1, 2, 0))

        if as_gray and img.ndim == 3:
            # RGB -> gray
            img = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(img.dtype)

        return img

    # ✅ 其他格式继续用 cv2
    flag = cv2.IMREAD_GRAYSCALE if as_gray else cv2.IMREAD_COLOR
    img = cv2.imread(path, flag)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img

def to_uint8_vis(img: np.ndarray) -> np.ndarray:
    """
    把 uint16/float32 等转成可视化的 uint8，用于 cv2.imwrite / debug保存
    """
    if img.dtype == np.uint8:
        return img

    x = img.astype(np.float32)
    # 归一化到 0~255
    x = x - x.min()
    if x.max() > 0:
        x = x / x.max()
    x = (x * 255.0).clip(0, 255).astype(np.uint8)
    return x

def crop_patches_from_image(image_path: str,
                            centers: Iterable[Tuple[float, float]],
                            patch_size, outdir: str,
                            prefix: str = "crop", as_gray: bool = False,
                            pad_mode: str = 'replicate') -> List[str]:
    os.makedirs(outdir, exist_ok=True)

    # imread_flag = cv2.IMREAD_GRAYSCALE if as_gray else cv2.IMREAD_COLOR
    # img = cv2.imread(image_path, imread_flag)

    img = read_image_any(image_path, as_gray=as_gray)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    print("img dtype:", img.dtype, "shape:", img.shape, "min/max:", img.min(), img.max())

    H, W = img.shape[:2]

    if isinstance(patch_size, int):
        w = h = int(patch_size)
    else:
        w = int(patch_size[0])
        h = int(patch_size[1])
    w = max(1, w)
    h = max(1, h)

    border_map = {
        'replicate': cv2.BORDER_REPLICATE,
        'reflect': cv2.BORDER_REFLECT_101,
        'constant': cv2.BORDER_CONSTANT,
    }
    border_type = border_map.get(str(pad_mode).lower(), cv2.BORDER_REPLICATE)

    saved_paths: List[str] = []
    half_w = w // 2
    half_h = h // 2

    for i, (cx, cy) in enumerate(centers):
        cx = float(cx)
        cy = float(cy)
        x1 = int(round(cx)) - half_w
        y1 = int(round(cy)) - half_h
        x2 = x1 + w
        y2 = y1 + h

        pad_left = max(0, -x1)
        pad_top = max(0, -y1)
        pad_right = max(0, x2 - W)
        pad_bottom = max(0, y2 - H)

        x1c = max(0, x1)
        y1c = max(0, y1)
        x2c = min(W, x2)
        y2c = min(H, y2)
        patch = img[y1c:y2c, x1c:x2c].copy()

        if pad_left or pad_right or pad_top or pad_bottom:
            if border_type == cv2.BORDER_CONSTANT:
                patch = cv2.copyMakeBorder(
                    patch, pad_top, pad_bottom, pad_left, pad_right,
                    borderType=border_type, value=0
                )
            else:
                patch = cv2.copyMakeBorder(
                    patch, pad_top, pad_bottom, pad_left, pad_right,
                    borderType=border_type
                )

        out_path = os.path.join(outdir, f"{prefix}_{i:04d}.png")
        # cv2.imwrite(out_path, patch)
        cv2.imwrite(out_path, to_uint8_vis(patch))
        saved_paths.append(out_path)

    return saved_paths


def parse_centers_inline(spec: str) -> List[Tuple[float, float]]:
    centers: List[Tuple[float, float]] = []
    if not spec:
        return centers
    # format: "x,y; x,y; ..."
    for token in spec.split(';'):
        token = token.strip()
        if not token:
            continue
        if ',' in token:
            xs, ys = token.split(',', 1)
        else:
            parts = token.split()
            if len(parts) != 2:
                continue
            xs, ys = parts
        try:
            centers.append((float(xs), float(ys)))
        except Exception:
            pass
    return centers


def load_centers_file(path: str) -> List[Tuple[float, float]]:
    centers: List[Tuple[float, float]] = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if ',' in line:
                xs, ys = line.split(',', 1)
            else:
                parts = line.split()
                if len(parts) != 2:
                    continue
                xs, ys = parts
            try:
                centers.append((float(xs), float(ys)))
            except Exception:
                pass
    return centers

# Image_20251130043635834.bmp default='2770, 1900' vertical
# Image_20251130043635834.bmp default='3400, 1150' horizon

# Image_20251130043817874.bmp default='2770, 1900' vertical
# Image_20251130043817874.bmp default='3330, 1180' horizon

# Image_20251130045214376.bmp  default='2030, 1580'   1500
# Image_20251130045214376.bmp  default='2030, 1580'   1500


def main():
    parser = argparse.ArgumentParser(description="Crop patches around specified centers and save.")
    parser.add_argument('--image', type=str,
                        default='../datasets/fibre/Image_20251130045214376.bmp',
                        help='Path to source image')
    parser.add_argument('--centers', type=str, default='1400, 1100', # 左右， 上下
                        help='Inline centers: "x,y; x,y; ..." or "x y; ..."')
    parser.add_argument('--centers_file', type=str, default='',
                        help='Text file with one coordinate per line: "x y" or "x,y"')
    parser.add_argument('--patch_size', type=str, default='800, 800',
                        help='Patch size: int (e.g. 41) or "W,H"')
    parser.add_argument('--outdir', type=str, default='',
                        help='Output directory; default is the image directory')
    parser.add_argument('--prefix', type=str, default='crop',
                        help='Filename prefix for saved patches')
    parser.add_argument('--as_gray', action='store_true', help='Read/save as grayscale')
    parser.add_argument('--pad_mode', type=str, default='replicate',
                        choices=['replicate', 'reflect', 'constant'],
                        help='Padding mode at borders')

    args = parser.parse_args()

    # parse patch size
    if ',' in args.patch_size:
        parts = args.patch_size.split(',')
        patch_size = (int(parts[0]), int(parts[1]))
    else:
        patch_size = int(args.patch_size)

    # parse centers from inline and/or file
    centers: List[Tuple[float, float]] = []
    if args.centers:
        centers.extend(parse_centers_inline(args.centers))
    if args.centers_file:
        centers.extend(load_centers_file(args.centers_file))

    # If still empty, try a default centers.txt next to the image
    if not centers:
        default_centers_path = os.path.join(os.path.dirname(os.path.abspath(args.image)), 'centers.txt')
        if os.path.isfile(default_centers_path):
            centers.extend(load_centers_file(default_centers_path))

    # If still empty, default to the image center (for quick sanity run)
    if not centers:
        img_tmp = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
        if img_tmp is None:
            raise FileNotFoundError(f'Cannot read image: {args.image}')
        Htmp, Wtmp = img_tmp.shape[:2]
        centers = [(Wtmp / 2.0, Htmp / 2.0)]

    # default outdir = image directory
    outdir = args.outdir or os.path.dirname(os.path.abspath(args.image))
    print(outdir, outdir)
    saved = crop_patches_from_image(
        image_path=args.image,
        centers=centers,
        patch_size=patch_size,
        outdir=outdir,
        prefix=args.prefix,
        as_gray=args.as_gray,
        pad_mode=args.pad_mode,
    )

    print(f'Saved {len(saved)} patches to: {outdir}')
    for p in saved[:5]:
        print('  ', p)


if __name__ == '__main__':
    main()
