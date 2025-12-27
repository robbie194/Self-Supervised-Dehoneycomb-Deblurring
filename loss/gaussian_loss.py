import torch
import torch.nn.functional as F

import numpy as np
import torch
import torch.nn.functional as F

def gaussian_loss(kernel, sigma=1.0):
    """
    计算模糊核的高斯损失，鼓励模糊核接近高斯分布
    :param kernel: 模糊核，形状为 [1, 1, H, W]
    :param sigma: 高斯分布的标准差
    :return: 高斯损失
    """
    # 获取当前输入张量的设备
    device = kernel.device

    # 创建高斯卷积核，确保卷积核在与输入张量相同的设备上
    kernel_size = kernel.shape[2]  # 假设 kernel 是 [1, 1, H, W]，这里获取 H 或 W 的大小
    x = torch.arange(-kernel_size//2 + 1, kernel_size//2 + 1, device=device).float()
    y = torch.arange(-kernel_size//2 + 1, kernel_size//2 + 1, device=device).float()
    x_grid, y_grid = torch.meshgrid(x, y, indexing='ij')  # 创建网格

    # 计算高斯核
    gaussian_kernel = torch.exp(-(x_grid**2 + y_grid**2) / (2 * sigma**2))
    gaussian_kernel = gaussian_kernel / gaussian_kernel.sum()  # 归一化，使其和为 1
    gaussian_kernel = gaussian_kernel.unsqueeze(0).unsqueeze(0)  # 调整形状为 [1, 1, H, W]

    # 计算高斯损失，使用卷积操作
    gaussian_loss = F.mse_loss(kernel, gaussian_kernel)

    return gaussian_loss

# 测试代码
if __name__ == "__main__":
    # 假设 out_k_m 是从神经网络中得到的输出模糊核，形状为 [1, 1, 21, 21]
    out_k_m = torch.randn(1, 1, 21, 21).cuda()  # 假设是 GPU 上的张量
    out_k_m = torch.randn(1, 1, 21, 21).cpu()  # 假设是 GPU 上的张量
    # 计算高斯损失
    loss = gaussian_loss(out_k_m)
    print("Gaussian Loss:", loss.item())


