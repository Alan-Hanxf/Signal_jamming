import torch
import torch.nn as nn
import math

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1 or classname.find('Linear') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

def batch_transform_inverse(y):
    """将 [-1, 1] 的 Tensor 转换回 [0, 1] 用于显示"""
    x = y.new(*y.size())
    if y.size()[1] == 1:
        x[:, 0, :, :] = y[:, 0, :, :] * 0.5 + 0.5
    else:
        x[:, 0, :, :] = y[:, 0, :, :] * 0.5 + 0.5
        x[:, 1, :, :] = y[:, 1, :, :] * 0.5 + 0.5
        x[:, 2, :, :] = y[:, 2, :, :] * 0.5 + 0.5
    return x

def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std

# --- 层定义封装 ---
def conv_bn_layer(in_channels, out_channels, kernel_size, stride=1, padding=0):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding),
        nn.BatchNorm2d(out_channels, momentum=0.1, eps=1e-5),
    )

def tconv_bn_layer(in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0):
    return nn.Sequential(
        nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding),
        nn.BatchNorm2d(out_channels, momentum=0.1, eps=1e-5),
    )

def fc_bn_layer(in_features, out_features):
    return nn.Sequential(
        nn.Linear(in_features, out_features),
        nn.BatchNorm1d(out_features)
    )