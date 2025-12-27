
import numpy as np
import cv2

from evaluate_deblur.evaluate_gt import calculate_psnr, calculate_ssim
from evaluate_deblur.evaluate_nogt import tenegrad_gradient, brenner_gradient, laplace_gradient, variance_method, \
    snr_method

def evaluate_gt(recon_img, gt_img):
    # 获取 recon_img 的尺寸
    h, w = recon_img.shape[:2]
    # 调整 gt_img 到 recon_img 的尺寸
    gt_img = cv2.resize(gt_img, (w, h), interpolation=cv2.INTER_LINEAR)

    # 转换为浮点类型
    gt_img = gt_img.astype(np.float32) / 255.0
    recon_img = recon_img.astype(np.float32) / 255.0

    # 计算 PSNR 和 SSIM
    psnr_value = calculate_psnr(gt_img, recon_img)
    ssim_value = calculate_ssim(gt_img, recon_img)
    print(f"PSNR: {psnr_value:.4f} ")
    print(f"SSIM: {ssim_value:.4f}")


def evaluate_no_gt(recon_img):
    brenner_value = brenner_gradient(recon_img)
    tenegrad_value = tenegrad_gradient(recon_img)
    laplace_value = laplace_gradient(recon_img)
    variance_value = variance_method(recon_img)
    snr_value = snr_method(recon_img)
    print(f"Brenner Gradient: {brenner_value:.4f}")
    print(f"Tenegrad Gradient: {tenegrad_value:.4f}")
    print(f"Laplace Gradient: {laplace_value:.4f}")
    print(f"Variance: {variance_value:.4f}")
    print(f"SNR: {snr_value:.4f} dB")
    print(f"---------------------------------")




# 示例用法
if __name__ == "__main__":
    # 加载原图和重建图
    base_path = "/home/robbie/tyf_code/refocus/SelfDeblurUpdate/result_use_die_portable/"
    base_path = ("/home/robbie/tyf_code/refocus/SelfDeblurUpdate/result_use_live_rotifer1/"
                 "change_net_three_syp_sm/")
    base_path = ("/home/robbie/tyf_code/refocus/SelfDeblurUpdate/results/"
                 "die_portable/")
    base_path = ("/home/robbie/tyf_code/refocus/SelfDeblurUpdate/datasets/"
                 "change_net_three/")

    # gt_img = cv2.imread(base_path + "ori_002-1.png", cv2.IMREAD_GRAYSCALE)

    # ori_img = cv2.imread(base_path + "ori_001.png", cv2.IMREAD_GRAYSCALE)
    recon_img = cv2.imread(base_path + "blur1.png", cv2.IMREAD_GRAYSCALE)

    # # 计算有参考清晰度评价指标
    # evaluate_gt(recon_img, gt_img)
    # 计算各种无参考清晰度评价指标
    # evaluate_no_gt(ori_img)
    evaluate_no_gt(recon_img)

#1 SNR: 3.2887
#2 SNR: 3.0469