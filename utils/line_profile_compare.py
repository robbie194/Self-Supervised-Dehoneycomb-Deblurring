import argparse
import os
from typing import List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np


IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def list_image_files(data_dir: str) -> List[str]:
    files = [
        os.path.join(data_dir, f)
        for f in sorted(os.listdir(data_dir))
        if f.lower().endswith(IMG_EXTS)
    ]
    if not files:
        raise FileNotFoundError(f"No image files found in: {data_dir}")
    return files


def read_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def validate_same_shape(images: List[np.ndarray]) -> Tuple[int, int]:
    h, w = images[0].shape[:2]
    for i, im in enumerate(images[1:], start=1):
        if im.shape[:2] != (h, w):
            raise ValueError(
                f"Image size mismatch at index {i}: {im.shape[:2]} vs {(h, w)}"
            )
    return h, w


def pick_line_interactively(img_gray: np.ndarray) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Pick a line by two mouse clicks. Enter confirms; r resets; q exits."""
    disp = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    base = disp.copy()
    points: List[Tuple[int, int]] = []

    def redraw():
        nonlocal disp
        disp = base.copy()
        if len(points) >= 1:
            cv2.circle(disp, points[0], 4, (0, 0, 255), -1, cv2.LINE_AA)
        if len(points) >= 2:
            cv2.circle(disp, points[1], 4, (0, 255, 0), -1, cv2.LINE_AA)
            cv2.line(disp, points[0], points[1], (255, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(
            disp,
            "Click 2 points. Enter=confirm, r=reset, q=quit",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(points) < 2:
                points.append((x, y))
            else:
                points[1] = (x, y)
            redraw()

    win = "Pick Line"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    redraw()

    while True:
        cv2.imshow(win, disp)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10):  # Enter
            if len(points) == 2:
                break
        elif key == ord("r"):
            points.clear()
            redraw()
        elif key == ord("q") or key == 27:  # q or ESC
            cv2.destroyWindow(win)
            raise RuntimeError("Line selection canceled by user.")

    cv2.destroyWindow(win)
    return points[0], points[1]


def sample_line_profile(img_gray: np.ndarray,
                        p0: Tuple[int, int],
                        p1: Tuple[int, int]) -> np.ndarray:
    """Bilinear sampling along line p0->p1."""
    x0, y0 = p0
    x1, y1 = p1
    n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    xs = np.linspace(x0, x1, n, dtype=np.float32)
    ys = np.linspace(y0, y1, n, dtype=np.float32)
    map_x = xs.reshape(1, -1)
    map_y = ys.reshape(1, -1)
    vals = cv2.remap(
        img_gray.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return vals.reshape(-1)


def draw_line_preview(img_gray: np.ndarray,
                      p0: Tuple[int, int],
                      p1: Tuple[int, int],
                      out_path: str) -> None:
    preview = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    cv2.circle(preview, p0, 4, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.circle(preview, p1, 4, (0, 255, 0), -1, cv2.LINE_AA)
    cv2.line(preview, p0, p1, (255, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(out_path, preview)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare grayscale profiles along one user-defined line across all images."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/home/robbie/tyf_code/refocus/SelfDeblurUpdateGaussian/celldata/3",
        help="Folder containing images with the same size.",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="/home/robbie/tyf_code/refocus/SelfDeblurUpdateGaussian/celldata/3/out_heng",
        help="Where to save profile outputs.",
    )
    parser.add_argument(
        "--line",
        type=str,
        default="",
        help="Optional fixed line as x0,y0,x1,y1. If empty, interactive selection is used.",
    )
    parser.add_argument(
        "--ref_index",
        type=int,
        default=0,
        help="Index of reference image for interactive line selection.",
    )
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    paths = list_image_files(args.data_dir)
    imgs = [read_gray(p) for p in paths]
    validate_same_shape(imgs)

    ref_index = int(np.clip(args.ref_index, 0, len(imgs) - 1))
    ref_img = imgs[ref_index]

    if args.line:
        vals = [int(v) for v in args.line.split(",")]
        if len(vals) != 4:
            raise ValueError("line must be x0,y0,x1,y1")
        p0 = (vals[0], vals[1])
        p1 = (vals[2], vals[3])
    else:
        p0, p1 = pick_line_interactively(ref_img)

    draw_line_preview(ref_img, p0, p1, os.path.join(args.outdir, "line_preview.png"))

    profiles = []
    names = [os.path.basename(p) for p in paths]
    for im in imgs:
        profiles.append(sample_line_profile(im, p0, p1))
    profiles = np.stack(profiles, axis=0)  # [N_img, N_pixel]

    x = np.arange(profiles.shape[1], dtype=np.int32)
    plt.figure(figsize=(12, 6), dpi=140)
    ax = plt.gca()
    ax.set_facecolor("#ffffff")
    for i, name in enumerate(names):
        plt.plot(x, profiles[i], linewidth=3.0, alpha=0.95, label=name)

    # Clean visual style: no grid/title/axis texts, larger legend.
    ax.grid(False)
    ax.set_title("")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="both", which="both", length=0, labelsize=30)

    # Keep only left/bottom spines for a cleaner look.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)

    leg = plt.legend(
        loc="best",
        fontsize=13,
        frameon=True,
        framealpha=0.92,
        facecolor="white",
        edgecolor="#d0d0d0",
    )
    plt.tight_layout()

    fig_path = os.path.join(args.outdir, "line_profile_compare.png")
    fig_svg_path = os.path.join(args.outdir, "line_profile_compare.svg")
    plt.savefig(fig_path)
    if leg is not None:
        leg.remove()
        plt.tight_layout()
    plt.savefig(fig_svg_path, format="svg")
    plt.close()

    np.save(os.path.join(args.outdir, "line_profile_compare.npy"), profiles.astype(np.float32))
    np.savetxt(
        os.path.join(args.outdir, "line_profile_compare.csv"),
        profiles,
        delimiter=",",
        fmt="%.6f",
        header=",".join(names),
        comments="",
    )
    with open(os.path.join(args.outdir, "line_profile_meta.txt"), "w", encoding="utf-8") as f:
        f.write(f"p0={p0}\n")
        f.write(f"p1={p1}\n")
        f.write(f"num_images={len(paths)}\n")
        f.write(f"profile_length={profiles.shape[1]}\n")
        f.write("files=\n")
        for p in paths:
            f.write(f"{p}\n")

    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
