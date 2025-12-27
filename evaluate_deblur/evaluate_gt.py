import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def calculate_psnr(img1, img2):
    """计算 PSNR（峰值信噪比）越大越好"""
    return peak_signal_noise_ratio(img1, img2, data_range=img2.max() - img2.min())

def calculate_ssim(img1, img2):
    """计算 SSIM（结构相似性指数）越接近 1，结构越相似"""
    return structural_similarity(img1, img2, data_range=img2.max() - img2.min(), multichannel=True)

# 示例用法
if __name__ == "__main__":
    # 加载原图和重建图
    gt_img = cv2.imread("ground_truth.jpg", cv2.IMREAD_COLOR)
    recon_img = cv2.imread("reconstructed_image.jpg", cv2.IMREAD_COLOR)

    # 转换为浮点类型
    gt_img = gt_img.astype(np.float32) / 255.0
    recon_img = recon_img.astype(np.float32) / 255.0

    # 计算 PSNR 和 SSIM
    psnr_value = calculate_psnr(gt_img, recon_img)
    ssim_value = calculate_ssim(gt_img, recon_img)

    print(f"PSNR: {psnr_value:.2f} dB")
    print(f"SSIM: {ssim_value:.4f}")
