import torch
import torch.nn as nn
import torchvision.transforms as transforms


def weights_init(m):
    """权重初始化函数"""
    classname = m.__class__.__name__
    if classname.find('Conv') != -1 or classname.find('Linear') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


def transform_inverse(y):
    """单张图像反归一化"""
    t = transforms.Normalize((-1,), (2,))
    return t(y)


def batch_transform_inverse(y):
    """批量图像反归一化，将 [-1, 1] 转换回 [0, 1]"""
    x = y.new(*y.size())
    if y.size()[1] == 1:
        x[:, 0, :, :] = y[:, 0, :, :] * 0.5 + 0.5
    else:
        x[:, 0, :, :] = y[:, 0, :, :] * 0.5 + 0.5
        x[:, 1, :, :] = y[:, 1, :, :] * 0.5 + 0.5
        x[:, 2, :, :] = y[:, 2, :, :] * 0.5 + 0.5
    return x


def reparameterize(mu, logvar):
    """VAE 重参数化技巧"""
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


def calculate_accuracy(logits, labels):
    """计算分类准确率"""
    preds = torch.argmax(logits, dim=1)
    correct = (preds == labels).float().sum()
    return (correct / labels.size(0)).item()
