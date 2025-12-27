import torch
import torch.nn.functional as F


def match_size(output, target):
    """
    调整输出和目标图像的尺寸，使其一致。
    """
    _, _, h_out, w_out = output.size()
    _, _, h_target, w_target = target.size()

    # 计算需要的 padding
    pad_h = max(0, h_target - h_out)
    pad_w = max(0, w_target - w_out)
    pad_top_out = pad_h // 2
    pad_bottom_out = pad_h - pad_top_out
    pad_left_out = pad_w // 2
    pad_right_out = pad_w - pad_left_out

    pad_h = max(0, h_out - h_target)
    pad_w = max(0, w_out - w_target)
    pad_top_target = pad_h // 2
    pad_bottom_target = pad_h - pad_top_target
    pad_left_target = pad_w // 2
    pad_right_target = pad_w - pad_left_target

    # 对两者进行padding，使其大小一致
    output_padded = F.pad(output, (pad_left_out, pad_right_out, pad_top_out, pad_bottom_out), mode='constant', value=0)
    target_padded = F.pad(target, (pad_left_target, pad_right_target, pad_top_target, pad_bottom_target),
                          mode='constant', value=0)

    return output_padded, target_padded


def compute_gradient_loss(output, target):
    """
    计算梯度损失（Gradient Loss），确保输出图像和清晰图像在局部纹理或边缘信息上保持一致性。

    Args:
        output (torch.Tensor): 网络输出的图像 (N, C, H1, W1)
        target (torch.Tensor): 清晰的参考图像 (N, C, H2, W2)

    Returns:
        torch.Tensor: 梯度损失值
    """
    # 确保尺寸一致
    output, target = match_size(output, target)

    # Sobel算子核，用于计算图像梯度
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=output.device).unsqueeze(
        0).unsqueeze(0)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=output.device).unsqueeze(
        0).unsqueeze(0)

    # 计算输出和目标图像的梯度
    grad_output_x = F.conv2d(output, sobel_x, padding=1, groups=output.size(1))
    grad_output_y = F.conv2d(output, sobel_y, padding=1, groups=output.size(1))
    grad_target_x = F.conv2d(target, sobel_x, padding=1, groups=target.size(1))
    grad_target_y = F.conv2d(target, sobel_y, padding=1, groups=target.size(1))

    # 计算梯度差的L1损失
    grad_loss_x = F.l1_loss(grad_output_x, grad_target_x)
    grad_loss_y = F.l1_loss(grad_output_y, grad_target_y)

    # 总梯度损失
    grad_loss = grad_loss_x + grad_loss_y

    return grad_loss

if __name__ == "__main__":
    # 示例使用
    output = torch.rand(1, 1, 174, 222)  # 假设网络输出
    target = torch.rand(1, 1, 180, 230)  # 假设清晰图像

    loss = compute_gradient_loss(output, target)
    print("Gradient Loss:", loss.item())
