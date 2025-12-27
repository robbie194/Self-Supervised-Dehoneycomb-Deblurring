
from __future__ import print_function
import argparse
import os
import sys

from loss.TVLoss import TVLoss
from loss.gaussian_loss import gaussian_loss
from loss.gradient_histogram import compute_histogram_loss
from loss.gradient_magnitude import compute_magnitude_loss
from loss.radial_trend_loss import radial_trend_loss
from loss.smoothness_loss import smoothness_loss
from loss.symmetry_loss import symmetry_loss
from loss.symmetry_rotate_loss import symmetry_rotate_loss
from networks.skip import skip
from networks.fcn import fcn
import glob
from skimage.io import imsave
import warnings
from tqdm import tqdm
from torch.optim.lr_scheduler import MultiStepLR
from utils.common_utils import *
from loss.SSIM import SSIM

parser = argparse.ArgumentParser()
parser.add_argument('--num_iter', type=int, default=4000, help='number of epochs of training')
parser.add_argument('--img_size', type=int, default=[256, 256], help='size of each image dimension')
parser.add_argument('--kernel_size', type=int, default=[21, 21], help='size of blur kernel [height, width]')
parser.add_argument('--data_path', type=str, default="datasets/pumpkin/", help='path to blurry image')
parser.add_argument('--data_name', type=str, default="2025-04-23_08-08-00.jpeg", help='data_name to blurry image')
parser.add_argument('--save_path', type=str, default="results/pumpkin/", help='path to save results')
parser.add_argument('--loss_opt', type=int, default=2, help='loss_opt '
                                                            '0:no, '
                                                            '1:symmetry, '
                                                            '2:symmetry+smoothness, '
                                                            '3:symmetry_plus, '
                                                            '4:symmetry_plus+smoothness',)
parser.add_argument('--new_size', type=int, default=200, help='new_size long side rescale')
parser.add_argument('--save_frequency', type=int, default=100, help='lfrequency to save results')
opt = parser.parse_args()
#print(opt)

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark =True
dtype = torch.cuda.FloatTensor

# torch.backends.cudnn.enabled = False
# torch.backends.cudnn.benchmark =False
# dtype = torch.float32  # 或者 torch.FloatTensor

warnings.filterwarnings("ignore")


INPUT = 'noise'
pad = 'reflection'
LR = 0.001
num_iter = opt.num_iter
reg_noise_std = 0.001

save_path = opt.save_path
os.makedirs(save_path, exist_ok=True)

files_source = (glob.glob(os.path.join(opt.data_path, '*.jpg')) +
                glob.glob(os.path.join(opt.data_path, '*.png')) +
                glob.glob(os.path.join(opt.data_path, '*.jpeg'))
                )
print("tyf files_source", files_source)
files_source.sort()

f_blur = None
# f_ref = None
for f in files_source:
    if opt.data_name in f:
        f_blur = f
    # if "ref" in f:
    #     f_ref = f

if f_blur is None:
    print(" f_blur is None")
    sys.exit(0)
# if f_ref is None:
#     print(" f_ref is None")
#     sys.exit(0)


imgname = os.path.basename(f_blur)
imgname = os.path.splitext(imgname)[0]
print("imgname", imgname)


_, imgs = get_image(f_blur, resize_longest_side=opt.new_size) # load image and convert to np.
y = np_to_torch(imgs).type(dtype)
print("tyf y", y.shape)

# _, img_ref = get_image(f_ref, -1) # load image and convert to np.
# y_ref = np_to_torch(img_ref).type(dtype)
# print("tyf y_ref", y_ref.shape)

img_size = imgs.shape
print("tyf img_size", img_size)
# ######################################################################
padh, padw = opt.kernel_size[0]-1, opt.kernel_size[1]-1
opt.img_size[0], opt.img_size[1] = img_size[1]+padh, img_size[2]+padw

'''
x_net define:
'''
input_depth = 8

net_input = get_noise(input_depth, INPUT, (opt.img_size[0], opt.img_size[1])).type(dtype)

net = skip( input_depth, 1,
            num_channels_down = [128, 128, 128, 128, 128],
            num_channels_up   = [128, 128, 128, 128, 128],
            num_channels_skip = [16, 16, 16, 16, 16],
            upsample_mode='bilinear',
            need_sigmoid=True, need_bias=True, pad=pad, act_fun='LeakyReLU')

net = net.type(dtype)

'''
k_net define:
'''
n_k = 200
net_input_kernel = get_noise(n_k, INPUT, (1, 1)).type(dtype)
net_input_kernel.squeeze_()

net_kernel = fcn(n_k, opt.kernel_size[0]*opt.kernel_size[1])
net_kernel = net_kernel.type(dtype)

'''
train define:
'''
# Losses
tv_weight = 1e-6 # usually large tv_weight for high noise level.
# And for Levin dataset (sigma -> 0),
# TVLoss is not necessary
tv_loss = TVLoss(tv_loss_weight=tv_weight)
# L1 = torch.nn.L1Loss(reduction='sum').type(dtype)

mse = torch.nn.MSELoss().type(dtype)
ssim = SSIM().type(dtype)

# optimizer
optimizer = torch.optim.Adam([{'params':net.parameters()},{'params':net_kernel.parameters(),'lr':1e-4}], lr=LR)
scheduler = MultiStepLR(optimizer, milestones=[700, 800, 900], gamma=0.5)  # learning rates

# initilization inputs
net_input_saved = net_input.detach().clone()
print("tyf net_input_saved", net_input_saved.shape)
net_input_kernel_saved = net_input_kernel.detach().clone()

'''
start SelfDeblur
'''
### start SelfDeblur


for step in tqdm(range(num_iter)):

    # input regularization
    net_input = net_input_saved + reg_noise_std*torch.zeros(net_input_saved.shape).type_as(net_input_saved.data).normal_()
    # print("tyf net_input", net_input.shape)

    # change the learning rate
    scheduler.step(step)
    optimizer.zero_grad()

    # get the network output
    out_x = net(net_input)
    out_k = net_kernel(net_input_kernel)

    out_k_m = out_k.view(-1,1,opt.kernel_size[0],opt.kernel_size[1])
    # print("tyf out_k_m", out_k_m.shape)  # torch.Size([1, 1, 21, 21])
    out_y = nn.functional.conv2d(out_x, out_k_m, padding=0, bias=None)
    # print("tyf out_y", out_y.shape)

    # out_x * out_k_m = out_y

    # total_loss = (mse(out_y,y) + tv_loss(out_x)
                   # + compute_magnitude_loss(out_y,y_ref) * 0.1
                   # + compute_histogram_loss(out_y,y_ref) * 0.1
                  # + radial_trend_loss(out_k_m)
                  # + symmetry_loss(out_k_m) * 0.1
                  # + symmetry_rotate_loss(out_k_m) * 0.1
                  # + smoothness_loss(out_k_m) * 0.1
                  # )
    # total_loss = 1-ssim(out_y, y) + tv_loss(out_x)


    # '0:no, '
    # '1:symmetry, '
    # '2:symmetry+smoothness, '
    # '3:symmetry_plus, '
    # '4:symmetry_plus+smoothness'

    total_loss = mse(out_y, y) + tv_loss(out_x)
    if opt.loss_opt == 1:
        total_loss += symmetry_loss(out_k_m) * 2
    elif opt.loss_opt == 2:
        total_loss += symmetry_loss(out_k_m) * 5
        total_loss += smoothness_loss(out_k_m) * 1
    elif opt.loss_opt == 3:
        total_loss += symmetry_rotate_loss(out_k_m) * 0.1
    elif opt.loss_opt == 4:
        total_loss += symmetry_rotate_loss(out_k_m) * 3
        total_loss += smoothness_loss(out_k_m) * 1
    else:
        pass

    total_loss.backward()
    optimizer.step()



    """
    just save
    """
    if (step+1) % opt.save_frequency == 0:
        #print('Iteration %05d' %(step+1))


        # 1. save restore images
        save_path_restore = os.path.join(save_path,
                                         f'x_{imgname}_{opt.kernel_size[0]}_{opt.loss_opt}.png')
        out_x_np = torch_to_np(out_x)
        out_x_np = out_x_np.squeeze()
        out_x_np = out_x_np[padh//2:padh//2+img_size[1], padw//2:padw//2+img_size[2]]
        # 假设 out_x_np 是你的浮点型图像数据
        out_x_np_normalized = (out_x_np - out_x_np.min()) / (out_x_np.max() - out_x_np.min())
        out_x_np_8bit = (out_x_np_normalized * 255).astype(np.uint8)
        # print("tyf out_x_np_8bit", out_x_np_8bit.shape, out_x_np_8bit)
        imsave(save_path_restore, out_x_np_8bit)

        # 2. save ori and restore images
        imgs_save = imgs[0]
        imgs_save_normalized = (imgs_save - imgs_save.min()) / (imgs_save.max() - imgs_save.min())
        imgs_save_8bit = (imgs_save_normalized * 255).astype(np.uint8)
        # print("tyf imgs_save", imgs_save_8bit.shape, imgs_save_8bit)
        save_path_ori = os.path.join(save_path, '%s_ori.png' % imgname)
        imsave(save_path_ori, imgs_save_8bit)
        # 定义空白区域的宽度（以像素为单位）
        gap_width = 10  # 你可以根据需要调整这个值
        # 获取两张图片的高度和宽度
        height, width = imgs_save_8bit.shape[:2]
        out_height, out_width = out_x_np_8bit.shape[:2]
        # 确保两张图片的高度相同，如果不是，可以选择调整高度或抛出错误
        if height != out_height:
            raise ValueError("两张图片的高度不一致，无法水平拼接。")
        # 创建空白区域
        gap = np.ones((height, gap_width), dtype=np.uint8) * 255  # 白色空白
        # 使用 hstack 进行水平拼接
        combined_image = np.hstack((imgs_save_8bit, gap, out_x_np_8bit))
        # 保存拼接后的图片
        save_path_combined = os.path.join(save_path, f'c_{imgname}_{opt.kernel_size[0]}_{opt.loss_opt}.png')
        Image.fromarray(combined_image).save(save_path_combined)
        # print(f"拼接后的图片已保存到 {save_path_combined}")

        # 3. save predict kernel
        save_path_kernel = os.path.join(save_path, f'k_{imgname}_{opt.kernel_size[0]}_{opt.loss_opt}.png')
        out_k_np = torch_to_np(out_k_m)
        out_k_np = out_k_np.squeeze()
        out_k_np /= np.max(out_k_np)
        # 假设 out_k_np 是你的浮点型图像数据
        out_k_np_normalized = (out_k_np - out_k_np.min()) / (out_k_np.max() - out_k_np.min())
        out_k_np_8bit = (out_k_np_normalized * 255).astype(np.uint8)

        # 原始图像是 21x21 的
        scale = 10  # 放大 10 倍，变成 210x210
        out_k_large = cv2.resize(out_k_np_8bit, (0, 0),
                                 fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

        save_path_kernel = os.path.join(save_path, f'k_{imgname}_{opt.kernel_size[0]}_{opt.loss_opt}.png')
        imsave(save_path_kernel, out_k_large)




        # # 4. save ori images
        # save_path_ori = os.path.join(save_path,
        #                                  f'ori_{imgname}.png')
        # imsave(save_path_ori, imgs_save_8bit)


        # -1. save model
        # torch.save(net, os.path.join(save_path, "%s_xnet.pth" % imgname))
        # torch.save(net_kernel, os.path.join(save_path, "%s_knet.pth" % imgname))
