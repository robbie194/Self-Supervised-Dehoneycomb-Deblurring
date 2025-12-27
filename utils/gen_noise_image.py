import numpy as np
from PIL import Image

def generate_noise_image(width, height, save_path=None):
    """
    Generate a 2D grayscale image filled with random noise.

    Args:
        width (int): Width of the image.
        height (int): Height of the image.
        save_path (str, optional): Path to save the image. If None, image won't be saved.

    Returns:
        Image: PIL Image object of the noise image.
    """
    # 生成一个 [height x width] 的 0~255 随机整数数组
    noise_array = np.random.randint(0, 256, (height, width), dtype=np.uint8)

    # 将数组转换为 PIL 灰度图像
    noise_image = Image.fromarray(noise_array, mode='L')

    # 如果提供保存路径则保存
    if save_path:
        noise_image.save(save_path)

    return noise_image

# 示例用法
if __name__ == "__main__":
    img = generate_noise_image(100, 100, save_path="noise_image_k.png")
    img.show()
