import torch
import torch.nn.functional as F

import torch
import torch.nn.functional as F

def smoothness_loss(kernel):
    """
    计算模糊核的平滑性损失，确保其没有剧烈边缘
    :param kernel: 模糊核，形状为 [1, 1, H, W]
    :return: 平滑性损失
    """
    # 获取当前输入张量的设备
    device = kernel.device

    # 创建卷积核，确保卷积核在与输入张量相同的设备上
    grad_kernel_x = torch.tensor([[[[1, -1]]]], device=device).float()  # 水平梯度
    grad_kernel_y = torch.tensor([[[[1], [-1]]]], device=device).float()  # 垂直梯度

    # 计算水平和垂直方向的梯度
    kernel_grad_x = F.conv2d(kernel, grad_kernel_x, padding=1)  # 计算水平梯度
    kernel_grad_y = F.conv2d(kernel, grad_kernel_y, padding=1)  # 计算垂直梯度

    # 计算梯度的L2范数损失
    grad_loss_x = torch.mean(kernel_grad_x ** 2)
    grad_loss_y = torch.mean(kernel_grad_y ** 2)

    # 总梯度损失
    total_grad_loss = grad_loss_x + grad_loss_y
    return total_grad_loss

# 测试代码
if __name__ == "__main__":
    # 假设 out_k_m 是从神经网络中得到的输出模糊核，形状为 [1, 1, 21, 21]
    out_k_m = torch.randn(1, 1, 21, 21).cuda()  # 假设是 GPU 上的张量

    # 计算平滑性损失
    loss = smoothness_loss(out_k_m)
    print("Smoothness Loss:", loss.item())



    # 示例使用
    out_k_m = torch.rand(1, 1, 22, 22)
    # 计算模糊核的对称性损失
    # 计算模糊核的平滑性损失
    grad_loss = smoothness_loss(out_k_m)
    print("Smoothness Loss:", grad_loss.item())
