import torch
import torch.nn.functional as F

def gradient_orientation_histogram(image, bins=36):
    """
    计算图像的梯度方向直方图。

    Args:
        image (torch.Tensor): 输入图像，形状为 (N, C, H, W)。
        bins (int): 方向直方图的分箱数。

    Returns:
        torch.Tensor: 梯度方向直方图，形状为 (N, bins)。
    """
    # Sobel 核
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=image.device).unsqueeze(0).unsqueeze(0)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=image.device).unsqueeze(0).unsqueeze(0)

    # 计算梯度
    grad_x = F.conv2d(image, sobel_x, padding=1, groups=image.size(1))
    grad_y = F.conv2d(image, sobel_y, padding=1, groups=image.size(1))

    # 梯度幅值和方向
    magnitude = torch.sqrt(grad_x**2 + grad_y**2)
    orientation = torch.atan2(grad_y, grad_x)  # 梯度方向

    # 将方向映射到 [0, 2π]
    orientation = (orientation + 2 * torch.pi) % (2 * torch.pi)

    # 计算方向直方图
    hist = torch.histc(orientation, bins=bins, min=0, max=2 * torch.pi, out=None)
    hist = hist / hist.sum()  # 归一化

    return hist

def compute_histogram_loss(output, target, bins=36):
    """
    计算梯度方向直方图的分布相似性损失。

    Args:
        output (torch.Tensor): 网络输出图像 (N, C, H, W)。
        target (torch.Tensor): 清晰的参考图像 (N, C, H, W)。
        bins (int): 方向直方图的分箱数。

    Returns:
        torch.Tensor: 直方图分布相似性损失。
    """
    # 计算梯度方向直方图
    hist_output = gradient_orientation_histogram(output, bins)
    hist_target = gradient_orientation_histogram(target, bins)

    # 使用 KL 散度作为分布损失
    loss = F.kl_div(hist_output.log(), hist_target, reduction='batchmean')
    return loss


if __name__ == "__main__":
    # 示例使用
    output = torch.rand(1, 1, 174, 222)  # 假设网络输出
    target = torch.rand(1, 1, 180, 230)  # 假设清晰图像
    loss = compute_histogram_loss(output, target)
    print("Histogram Loss:", loss.item())
