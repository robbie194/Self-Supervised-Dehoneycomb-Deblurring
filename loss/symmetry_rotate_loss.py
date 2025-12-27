import torch
import torch.nn.functional as F


def rotate_tensor_with_padding(tensor, angle):
    """
    对 2D 张量进行旋转，中心点固定，超出范围的点丢弃，新增区域填充为 -1
    :param tensor: 输入张量，形状为 [1, 1, H, W]
    :param angle: 旋转角度（以度为单位）
    :return: 旋转后的张量
    """
    # 获取张量的高度和宽度
    _, _, H, W = tensor.shape

    # 中心点坐标
    center_x = (W - 1) / 2.0
    center_y = (H - 1) / 2.0

    # 角度转弧度
    rad_angle = torch.deg2rad(torch.tensor(angle, device=tensor.device))
    cos_val = torch.cos(rad_angle)
    sin_val = torch.sin(rad_angle)

    # 创建输出张量，默认填充为 -1
    rotated_tensor = torch.full_like(tensor, -1)

    # 遍历每个像素点，计算旋转后的位置
    for y in range(H):
        for x in range(W):
            # 原始坐标相对于中心的偏移
            rel_x = x - center_x
            rel_y = y - center_y

            # 旋转后的相对坐标
            new_x = cos_val * rel_x - sin_val * rel_y + center_x
            new_y = sin_val * rel_x + cos_val * rel_y + center_y

            # 使用张量操作代替 round，并严格检查边界
            new_x = int(torch.clamp(torch.round(new_x), 0, W - 1).item())
            new_y = int(torch.clamp(torch.round(new_y), 0, H - 1).item())

            # 将原像素值放置到新位置
            rotated_tensor[0, 0, new_y, new_x] = tensor[0, 0, y, x]

    return rotated_tensor

def symmetry_rotate_loss(kernel, angles=[45, 90, 135, 180, 225, 270, 315]):
    """
    计算模糊核的中心对称性损失，利用旋转对称性
    :param kernel: 模糊核，形状为 [1, 1, H, W]
    :param angles: 旋转的角度列表
    :return: 中心对称性损失
    """
    # 获取高度和宽度
    _, _, H, W = kernel.shape

    # 确定中心坐标
    center_x = (W - 1) / 2.0
    center_y = (H - 1) / 2.0

    # 初始化总损失
    total_loss = 0.0
    valid_angle_count = 0

    for angle in angles:
        # 旋转模糊核
        rotated_kernel = rotate_tensor_with_padding(kernel, angle)

        # 遍历每个像素，计算对称损失
        mask = rotated_kernel != -1  # 忽略旋转新增值的位置
        valid_kernel = kernel[mask]  # 原始核的有效部分
        valid_rotated = rotated_kernel[mask]  # 旋转后核的有效部分

        if valid_kernel.numel() > 0 and valid_rotated.numel() > 0:
            # 计算当前角度的损失
            loss = F.mse_loss(valid_kernel, valid_rotated)
            total_loss += loss
            valid_angle_count += 1

    # 平均损失
    if valid_angle_count > 0:
        total_loss /= valid_angle_count

    return total_loss


if __name__ == "__main__":
    # 示例使用
    out_k_m = torch.rand(1, 1, 21, 21).to(torch.float32)

    angle = 90 + 45  # 逆时针旋转角度
    rotated_kernel = rotate_tensor_with_padding(out_k_m, angle)
    print("out_k_m", out_k_m)
    print("rotated_kernel", rotated_kernel)

    # 计算对称性损失
    loss = symmetry_rotate_loss(out_k_m)
    print(f"Symmetry Loss: {loss.item()}")

