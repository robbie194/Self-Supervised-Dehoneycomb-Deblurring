import argparse
import os
from typing import List

import cv2


IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def list_images(data_dir: str) -> List[str]:
    files = []
    for name in sorted(os.listdir(data_dir)):
        if name.lower().endswith(IMG_EXTS):
            files.append(os.path.join(data_dir, name))
    return files


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resize all images by specifying target long side (aspect ratio preserved)."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="/home/robbie/tyf_code/refocus/SelfDeblurUpdateGaussian/celldata/4",
        help="Folder containing source images.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/home/robbie/tyf_code/refocus/SelfDeblurUpdateGaussian/celldata/4_resized",
        help="Folder to save resized images.",
    )
    parser.add_argument(
        "--long_side",
        type=int,
        default=400,
        help="Target long side length. Short side is computed by aspect ratio.",
    )
    parser.add_argument(
        "--interp",
        type=str,
        default="cubic",
        choices=["area", "linear", "cubic", "nearest", "lanczos"],
        help="Interpolation method.",
    )
    args = parser.parse_args()
    if args.long_side <= 0:
        raise ValueError("--long_side must be > 0")

    interp_map = {
        "area": cv2.INTER_AREA,
        "linear": cv2.INTER_LINEAR,
        "cubic": cv2.INTER_CUBIC,
        "nearest": cv2.INTER_NEAREST,
        "lanczos": cv2.INTER_LANCZOS4,
    }
    interp = interp_map[args.interp]

    ensure_dir(args.output_dir)
    paths = list_images(args.input_dir)
    if not paths:
        raise FileNotFoundError(f"No image files found in: {args.input_dir}")

    count = 0
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"[WARN] Skip unreadable file: {p}")
            continue
        h, w = img.shape[:2]
        cur_long = max(h, w)
        if cur_long <= 0:
            print(f"[WARN] Skip invalid size image: {p}")
            continue
        scale = float(args.long_side) / float(cur_long)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
        out_path = os.path.join(args.output_dir, os.path.basename(p))
        ok = cv2.imwrite(out_path, resized)
        if ok:
            count += 1
        else:
            print(f"[WARN] Failed to write: {out_path}")

    print(f"Done. Saved {count}/{len(paths)} resized images to: {args.output_dir}")


if __name__ == "__main__":
    main()
