import sys
import os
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

def resize_factor(image, factor):
    # 获取原始图像的宽度和高度
    h, w = image.shape[:2]
    new_width, new_height = w * factor, h * factor
    # 使用 OpenCV 的 resize 函数进行缩放
    resized_image = cv2.resize(image, (new_width, new_height))
    return resized_image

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
    color = 0  # 线条颜色 (黑色)
    thickness = 1  # 线条粗细
    cv2.line(img_with_line, start_point, end_point, color, thickness)
    # 提取线条上的像素值
    line_pixels = cv2.line(np.zeros_like(img), start_point, end_point, 1, thickness=thickness)
    pixel_positions = np.where(line_pixels == 1)
    pixel_values = img[pixel_positions]
    # print("pixel_values", pixel_values)
    # 将像素位置和数值存储为一维数组
    positions = np.arange(len(pixel_values))  # 横坐标为索引位置
    return positions, pixel_values, img_with_line


def crop_and_save(img, start_point, end_point, save_path):
    """
    从输入图像中抠出一个矩形区域，并保存为PNG格式。

    参数:
    - img: 输入图像，应该是灰度（黑白）图，numpy数组。
    - start_point: (x, y) 左上角坐标。
    - end_point: (x, y) 右下角坐标。
    - save_path: 保存文件的完整路径，例如 'output/crop1.png'
    """
    # 确保路径存在
    # os.makedirs(os.path.dirname(save_path), exist_ok=True)

    x1, y1 = start_point
    x2, y2 = end_point

    # 做边界检查
    h, w = img.shape
    x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
    y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))

    # 裁剪
    cropped_img = img[y1:y2, x1:x2]

    # 保存
    cv2.imwrite(save_path, cropped_img)
    print(f"裁剪区域保存到: {save_path}")


def main():

    image_path = "pumpkin/pumpkin_ori.png"  # 替换为你的图像路径
    img_cons = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img_cons = resize_factor(img_cons, 2)
    # left_right = -2
    # un_down = 3
    # img_cons = shift_image(img_cons, left_right, un_down)
    # cv2.imwrite("x_008_21_2-shifted_img.png", img_cons)
    # sys.exit(0)


    image_path = "pumpkin/pumpkin_map.jpg"  # 替换为你的图像路径
    img2 = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img2 = resize_factor(img2, 2)
    # img[:un_down, :] = 255
    # img[:, left_right:] = 255
    # if img is None:
    #     print("Failed to load image. Check the path.")
    #     return


    image_path = "pumpkin/pumpkin_self.png"  # 替换为你的图像路径
    img3 = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img3 = resize_factor(img3, 2)

    image_path = "pumpkin/pumpkin_ours.png"  # 替换为你的图像路径
    img4 = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img4 = resize_factor(img4, 2)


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

    # start_point, end_point = (108, 124), (159, 177)     # plate left line
    # start_point, end_point = (160, 226), (207, 172)   # plate right line
    # start_point, end_point = (80, 0), (100, 20)     # plate crop1
    # start_point, end_point = (327, 101), (367, 141)   # plate crop2

    # start_point, end_point = (245, 108), (345, 208)     # pumpkin crop1
    start_point, end_point = (141, 134), (241, 234)   # pumpkin crop2

    crop_and_save(img_cons, start_point, end_point, "./pumpkin/pumpkin_ori_crop2.png")
    crop_and_save(img2, start_point, end_point, "./pumpkin/pumpkin_map_crop2.png")
    crop_and_save(img3, start_point, end_point, "./pumpkin/pumpkin_self_crop2.png")
    crop_and_save(img4, start_point, end_point, "./pumpkin/pumpkin_ours_crop2.png")





    sys.exit()




    # get_line_pixel
    positions, pixel_values1, img_with_line1 = get_line_pixel(img_cons, start_point, end_point)
    positions, pixel_values2, img_with_line2 = get_line_pixel(img2, start_point, end_point)
    positions, pixel_values3, img_with_line3 = get_line_pixel(img3, start_point, end_point)
    positions, pixel_values4, img_with_line4 = get_line_pixel(img4, start_point, end_point)



    # 显示图像和绘制结果
    plt.figure(figsize=(4.5, 2.5))
    # # 第一个图像
    # plt.subplot(1, 3, 1)
    # plt.imshow(img_with_line1, cmap="gray")
    # plt.title("origin")
    # plt.axis("off")
    #
    # # 第二个图像
    # plt.subplot(1, 3, 2)
    # plt.imshow(img_with_line2, cmap="gray")
    # plt.title("deblur")
    # plt.axis("off")
    #
    # # 两条折线图
    # plt.subplot(1, 3, 3)
    plt.plot(positions, pixel_values1, label="Blurry", color="black", linestyle="-")
    plt.plot(positions, pixel_values2, label="MAP+RL", color="blue", linestyle="-", )
    plt.plot(positions, pixel_values3, label="SelfDeblur", color="green", linestyle="-", )
    plt.plot(positions, pixel_values4, label="Ours", color="red", linestyle="-", )

    # plt.title("Pixel Intensity along the Lines")
    # plt.xlabel("Position")
    # plt.ylabel("Pixel Value")
    # plt.legend(loc="best")  # 添加图例
    plt.grid(False)
    # 调整布局
    plt.tight_layout()

    # 设置四周边框（脊线）颜色为白色
    ax = plt.gca()  # 获取当前子图对象
    for spine in ax.spines.values():
        spine.set_color('white')

    svg_path = f"Start Point {start_point}, End Point {end_point}-v2.svg"
    plt.savefig(svg_path, format='svg', bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    main()
