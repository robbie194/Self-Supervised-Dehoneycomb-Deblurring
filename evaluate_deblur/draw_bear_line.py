import sys

import cv2
import numpy as np
import matplotlib.pyplot as plt

import numpy as np

def shift_image(img, x_shift, y_shift):
    """
    将图像在水平和垂直方向上移动，空白区域填充为 0。

    Args:
        img: 输入图像，单通道（灰度图），NumPy 数组。
        x_shift: 水平方向的移动像素数，正值向右，负值向左。
        y_shift: 垂直方向的移动像素数，正值向下，负值向上。

    Returns:
        shifted_img: 移动后的图像。
    """
    # 获取图像尺寸
    h, w = img.shape

    # 创建一个与输入图像相同大小的空图像，初始值为 0
    shifted_img = np.ones_like(img, dtype=img.dtype) * 255

    # 计算移动后目标区域的范围
    x_start_src = max(0, -x_shift)  # 原图起始 X
    x_end_src = min(w, w - x_shift)  # 原图结束 X
    y_start_src = max(0, -y_shift)  # 原图起始 Y
    y_end_src = min(h, h - y_shift)  # 原图结束 Y

    # 计算新图像中的目标区域
    x_start_dst = max(0, x_shift)  # 目标起始 X
    x_end_dst = min(w, w + x_shift)  # 目标结束 X
    y_start_dst = max(0, y_shift)  # 目标起始 Y
    y_end_dst = min(h, h + y_shift)  # 目标结束 Y

    # 将原图像素移动到新图像的目标位置
    shifted_img[y_start_dst:y_end_dst, x_start_dst:x_end_dst] = img[y_start_src:y_end_src, x_start_src:x_end_src]

    return shifted_img



# 全局变量用于存储用户点击的点
points = []

def onclick(event):
    """鼠标点击事件处理函数"""
    if len(points) < 2:
        # 记录点击的点
        points.append((int(event.xdata), int(event.ydata)))
        print(f"Point {len(points)} selected: {points[-1]}")

        if len(points) == 2:
            plt.close()  # 当两点选定后，关闭图像窗口


def get_line_pixel(img, start_point, end_point):
    # 在图像上绘制线条
    img_with_line = img.copy()
    color = 255  # 线条颜色 (白色)
    thickness = 1  # 线条粗细
    cv2.line(img_with_line, start_point, end_point, color, thickness)
    # 提取线条上的像素值
    line_pixels = cv2.line(np.zeros_like(img), start_point, end_point, 1, thickness=thickness)
    pixel_positions = np.where(line_pixels == 1)
    pixel_values = img[pixel_positions]
    print("pixel_values", pixel_values)
    # 将像素位置和数值存储为一维数组
    positions = np.arange(len(pixel_values))  # 横坐标为索引位置
    return positions, pixel_values, img_with_line


def main():

    image_path = "../result_use_die_polar/x_008_21_2.png"  # 替换为你的图像路径
    img_cons = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    left_right = -2
    un_down = 3

    img_cons = shift_image(img_cons, left_right, un_down)
    # cv2.imwrite("x_008_21_2-shifted_img.png", img_cons)
    # sys.exit(0)

    image_path = "../result_use_die_polar/ori_008.png"  # 替换为你的图像路径
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img[:un_down, :] = 255
    img[:, left_right:] = 255


    if img is None:
        print("Failed to load image. Check the path.")
        return
    # 显示图像并等待用户选择起点和终点
    print("Click to select the start and end points for the line...")
    plt.imshow(img_cons, cmap="gray")
    plt.title("Select two points for the line")
    plt.axis("off")
    # 连接鼠标事件
    cid = plt.gcf().canvas.mpl_connect('button_press_event', onclick)
    plt.show()

    # 检查是否获得了两点
    if len(points) != 2:
        print("Two points not selected. Exiting.")
        return

    # 获取起点和终点
    start_point, end_point = points
    print(f"Start Point: {start_point}, End Point: {end_point}")
    # start_point, end_point = (124, 171), (144, 157)
    print(f"Final Start Point: {start_point}, End Point: {end_point}")

    # get_line_pixel
    positions, pixel_values1, img_with_line1 = get_line_pixel(img, start_point, end_point)
    positions, pixel_values2, img_with_line2 = get_line_pixel(img_cons, start_point, end_point)


    # 显示图像和绘制结果
    plt.figure(figsize=(15, 5))
    # 第一个图像
    plt.subplot(1, 3, 1)
    plt.imshow(img_with_line1, cmap="gray")
    plt.title("origin")
    plt.axis("off")

    # 第二个图像
    plt.subplot(1, 3, 2)
    plt.imshow(img_with_line2, cmap="gray")
    plt.title("deblur")
    plt.axis("off")

    # 两条折线图
    plt.subplot(1, 3, 3)
    plt.plot(positions, pixel_values1, label="Blurry", color="blue", linestyle="-", marker="o")
    plt.plot(positions, pixel_values2, label="Ours", color="red", linestyle="-", marker="s")
    plt.title("Pixel Intensity along the Lines")
    plt.xlabel("Position")
    plt.ylabel("Pixel Value")
    # plt.legend(loc="best")  # 添加图例
    plt.grid(False)

    # 调整布局
    plt.tight_layout()
    svg_path = f"Pola_Bear.svg"
    plt.savefig(svg_path, format='svg', bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    main()
