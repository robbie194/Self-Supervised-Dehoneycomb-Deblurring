
import torch
import torch.nn.functional as F

def compute_magnitude_loss(output, target):
    """
    计算梯度幅值分布的统计损失。

    Args:
        output (torch.Tensor): 网络输出图像 (N, C, H, W)。
        target (torch.Tensor): 清晰的参考图像 (N, C, H, W)。

    Returns:
        torch.Tensor: 梯度幅值分布的损失。
    """
    # Sobel 核
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=output.device).unsqueeze(0).unsqueeze(0)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=output.device).unsqueeze(0).unsqueeze(0)

    # 计算梯度幅值
    grad_output_x = F.conv2d(output, sobel_x, padding=1, groups=output.size(1))
    grad_output_y = F.conv2d(output, sobel_y, padding=1, groups=output.size(1))
    grad_target_x = F.conv2d(target, sobel_x, padding=1, groups=target.size(1))
    grad_target_y = F.conv2d(target, sobel_y, padding=1, groups=target.size(1))

    magnitude_output = torch.sqrt(grad_output_x**2 + grad_output_y**2)
    magnitude_target = torch.sqrt(grad_target_x**2 + grad_target_y**2)

    # 计算幅值的均值和标准差
    mean_output, std_output = magnitude_output.mean(), magnitude_output.std()
    mean_target, std_target = magnitude_target.mean(), magnitude_target.std()

    # 使用 L2 损失
    loss = (mean_output - mean_target)**2 + (std_output - std_target)**2
    return loss


if __name__ == "__main__":
    # 示例使用
    output = torch.rand(1, 1, 174, 222)  # 假设网络输出
    target = torch.rand(1, 1, 180, 230)  # 假设清晰图像
    loss = compute_magnitude_loss(output, target)
    print("Magnitude Loss:", loss.item())
