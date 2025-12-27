import torch
import torch.nn.functional as F

import torch
import torch.nn.functional as F


def symmetry_loss(kernel):
    """
    计算模糊核的中心对称性损失
    :param kernel: 模糊核，形状为 [1, 1, H, W]
    :return: 中心对称性损失
    """
    # 获取高度和宽度
    _, _, H, W = kernel.shape

    # 确保左右对称部分的宽度一致
    if W % 2 == 0:
        left_half = kernel[:, :, :, :W // 2]  # 左半部分
        right_half = kernel[:, :, :, -W // 2:]  # 右半部分
    else:
        left_half = kernel[:, :, :, :W // 2]  # 左半部分
        right_half = kernel[:, :, :, W // 2 + 1:]  # 右半部分 (裁剪掉一个元素)

    # 水平翻转右半部分
    right_half_flip = torch.flip(right_half, dims=[3])

    # 计算左右对称损失
    left_right_symmetry_loss = F.mse_loss(left_half, right_half_flip)

    # 计算上下对称差异
    if H % 2 == 0:
        top_half = kernel[:, :, :H // 2, :]  # 上半部分
        bottom_half = kernel[:, :, -H // 2:, :]  # 下半部分
    else:
        top_half = kernel[:, :, :H // 2, :]  # 上半部分
        bottom_half = kernel[:, :, H // 2 + 1:, :]  # 下半部分 (裁剪掉一个元素)

    # 垂直翻转下半部分
    bottom_half_flip = torch.flip(bottom_half, dims=[2])

    # 计算上下对称损失
    top_bottom_symmetry_loss = F.mse_loss(top_half, bottom_half_flip)

    # 总对称性损失
    total_symmetry_loss = left_right_symmetry_loss + top_bottom_symmetry_loss
    return total_symmetry_loss



if __name__ == "__main__":
    # 示例使用
    out_k_m = torch.rand(1, 1, 21, 21)
    # 计算模糊核的对称性损失
    loss = symmetry_loss(out_k_m)
    print("Symmetry Loss:", loss.item())
