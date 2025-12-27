import torch
import torch.nn.functional as F

def generate_distance_matrix(size):
    """
    生成径向距离矩阵
    :param size: 模糊核大小（size x size）
    :return: 距离矩阵，形状为 [size, size]
    """
    center = size // 2
    x = torch.arange(0, size).float() - center
    y = torch.arange(0, size).float() - center
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    distance_matrix = torch.sqrt(xx**2 + yy**2)
    return distance_matrix

def radial_trend_loss(kernel):
    """
    计算模糊核的径向能量递减趋势损失
    :param kernel: 模糊核，形状为 [1, 1, H, W]
    :return: 径向趋势损失
    """
    _, _, H, W = kernel.shape
    distance_matrix = generate_distance_matrix(H).to(kernel.device)
    distance_matrix = distance_matrix / distance_matrix.max()  # 归一化到 [0, 1]

    # 将模糊核展开为一维
    kernel_flat = kernel.view(-1)
    distance_flat = distance_matrix.view(-1)

    # 计算模糊核值与距离的负相关性
    kernel_mean = kernel_flat.mean()
    distance_mean = distance_flat.mean()
    covariance = ((kernel_flat - kernel_mean) * (distance_flat - distance_mean)).mean()
    variance_distance = ((distance_flat - distance_mean) ** 2).mean()

    correlation = -covariance / (variance_distance + 1e-8)  # 负相关性
    return correlation




if __name__ == "__main__":
    # 示例使用
    kernel_size = 31
    out_k_m = torch.rand(1, 1, kernel_size, kernel_size)  # 随机初始化模糊核

    # 计算总损失
    loss = radial_trend_loss(out_k_m)
    print("Radial Trend loss:", loss.item())
