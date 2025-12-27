import numpy as np
import cv2
from scipy.ndimage import laplace, sobel

import torch
import piq
import cv2
from torchvision import transforms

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



def run_all(test_img):

    # 转换为浮点类型
    test_img = test_img.astype(np.float32) / 255.0
    # 计算各种无参考清晰度评价指标
    brenner_value = brenner_gradient(test_img)
    tenegrad_value = tenegrad_gradient(test_img)
    laplace_value = laplace_gradient(test_img)
    variance_value = variance_method(test_img)
    # snr_value = snr_method(test_img)
    edge_energy = fft_high_freq_energy(test_img)

    print(f"Brenner Gradient: {brenner_value:.2f}")
    print(f"Tenegrad Gradient: {tenegrad_value:.2f}")
    print(f"Laplace Gradient: {laplace_value:.2f}")
    print(f"Variance: {variance_value:.2f}")
    # print(f"SNR: {snr_value:.2f} dB")
    print(f"fft_high: {edge_energy:.2f} ")
    print(f"=============")

# 示例用法
if __name__ == "__main__":

    # test_img = cv2.imread("../results/resolution_plate/2025-04-23_08-15-13_ori.png", cv2.IMREAD_GRAYSCALE)
    # run_all(test_img)
    # test_img = cv2.imread("../results/resolution_plate/x_2025-04-23_08-15-13_25_0.png", cv2.IMREAD_GRAYSCALE)
    # run_all(test_img)
    # test_img = cv2.imread("../results/resolution_plate/x_2025-04-23_08-15-13_25_2.png", cv2.IMREAD_GRAYSCALE)
    # run_all(test_img)


    # test_img = cv2.imread("plate/plate_ori.png", cv2.IMREAD_GRAYSCALE)
    # run_all(test_img)
    # test_img = cv2.imread("plate/plate_map.jpg", cv2.IMREAD_GRAYSCALE)
    # run_all(test_img)
    # test_img = cv2.imread("plate/plate_self.png", cv2.IMREAD_GRAYSCALE)
    # run_all(test_img)
    # test_img = cv2.imread("plate/plate_ours.png", cv2.IMREAD_GRAYSCALE)
    # run_all(test_img)

    test_img = cv2.imread("pumpkin/pumpkin_ori.png", cv2.IMREAD_GRAYSCALE)
    run_all(test_img)
    test_img = cv2.imread("pumpkin/pumpkin_map.jpg", cv2.IMREAD_GRAYSCALE)
    run_all(test_img)
    test_img = cv2.imread("pumpkin/pumpkin_self.png", cv2.IMREAD_GRAYSCALE)
    run_all(test_img)
    test_img = cv2.imread("pumpkin/pumpkin_ours.png", cv2.IMREAD_GRAYSCALE)
    run_all(test_img)
    test_img = cv2.imread("pumpkin/x_2025-04-23_08-08-00_21_4.png", cv2.IMREAD_GRAYSCALE)
    run_all(test_img)