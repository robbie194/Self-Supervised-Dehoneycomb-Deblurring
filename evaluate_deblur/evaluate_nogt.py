import argparse
import os
from typing import Dict, List

import cv2
import numpy as np
from scipy.ndimage import laplace, sobel

"""
都是越大越好
"""


def brenner_gradient(img):
    """Brenner 梯度法"""
    grad = np.diff(img, axis=1) ** 2
    return grad.sum()

def tenegrad_gradient(img):
    """Tenegrad 梯度法"""
    gx = sobel(img, axis=0)
    gy = sobel(img, axis=1)
    grad_magnitude = np.sqrt(gx ** 2 + gy ** 2).mean()
    return grad_magnitude #(grad_magnitude > 14).sum()

def laplace_gradient(img):
    """Laplace 梯度法"""
    return np.sum(np.abs(laplace(img)))

def variance_method(img):
    """方差法"""
    return img.var()

# def snr_method(img):
#     """信噪比 (SNR) 方法"""
#     mean_signal = np.mean(img)
#     std_noise = np.std(img)
#     return 10 * np.log10(mean_signal / std_noise)


def fft_high_freq_energy2(gray):
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-5)

    h, w = magnitude_spectrum.shape
    center_square = magnitude_spectrum[h // 4:3 * h // 4, w // 4:3 * w // 4]
    edge_energy = magnitude_spectrum.sum() - center_square.sum()
    return edge_energy


def fft_high_freq_energy(gray):
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift) ** 2  # 用能量代替 log

    h, w = magnitude.shape
    center_square = magnitude[h // 4:3 * h // 4, w // 4:3 * w // 4]
    edge_energy = magnitude.sum() - center_square.sum()

    return edge_energy



def run_all(test_img) -> Dict[str, float]:

    # 转换为浮点类型
    test_img = test_img.astype(np.float32) / 255.0
    # 计算各种无参考清晰度评价指标
    brenner_value = brenner_gradient(test_img)
    tenegrad_value = tenegrad_gradient(test_img)
    laplace_value = laplace_gradient(test_img)
    variance_value = variance_method(test_img)
    # snr_value = snr_method(test_img)
    edge_energy = fft_high_freq_energy(test_img)

    return {
        "brenner": float(brenner_value),
        "tenegrad": float(tenegrad_value),
        "laplace": float(laplace_value),
        "variance": float(variance_value),
        "fft_high": float(edge_energy),
    }


def list_images(folder: str) -> List[str]:
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    return [
        os.path.join(folder, f)
        for f in sorted(os.listdir(folder))
        if f.lower().endswith(exts)
    ]


def write_txt(out_txt: str, rows: List[Dict[str, float]]) -> None:
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("image\tbrenner\ttenegrad\tlaplace\tvariance\tfft_high\n")
        for r in rows:
            f.write(
                f"{r['image']}\t"
                f"{r['brenner']:.6f}\t"
                f"{r['tenegrad']:.6f}\t"
                f"{r['laplace']:.6f}\t"
                f"{r['variance']:.6f}\t"
                f"{r['fft_high']:.6f}\n"
            )

# 示例用法
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="No-GT sharpness metrics for all images in a folder.")
    parser.add_argument(
        "--input_dir",
        type=str,
        default="/home/robbie/tyf_code/refocus/SelfDeblurUpdateGaussian/celldata/4_resized",
        help="Folder containing images to evaluate.",
    )
    parser.add_argument(
        "--out_txt",
        type=str,
        default="nogt_metrics.txt",
        help="Output txt path.",
    )
    parser.add_argument(
        "--sort_by",
        type=str,
        default="",
        choices=["", "brenner", "tenegrad", "laplace", "variance", "fft_high"],
        help="Optional metric name to sort descending.",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        raise FileNotFoundError(f"input_dir not found: {args.input_dir}")

    paths = list_images(args.input_dir)
    if not paths:
        raise FileNotFoundError(f"No image files in: {args.input_dir}")

    rows = []
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"[WARN] Skip unreadable: {p}")
            continue
        m = run_all(img)
        m["image"] = os.path.basename(p)
        rows.append(m)
        print(
            f"{m['image']} | "
            f"Brenner={m['brenner']:.2f}, "
            f"Tenegrad={m['tenegrad']:.4f}, "
            f"Laplace={m['laplace']:.2f}, "
            f"Var={m['variance']:.6f}, "
            f"FFT={m['fft_high']:.2f}"
        )

    if args.sort_by:
        rows = sorted(rows, key=lambda x: x[args.sort_by], reverse=True)

    write_txt(args.out_txt, rows)
    print(f"Saved metrics to: {args.out_txt}")
