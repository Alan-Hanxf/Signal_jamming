import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class PerceptualLoss(nn.Module):
    """
    感知损失 (Perceptual Loss)
    使用预训练的 VGG19 网络提取特征，计算生成图像和真实图像之间的特征差异
    """

    def __init__(self, device, layers=None):
        super(PerceptualLoss, self).__init__()
        if layers is None:
            layers = ['3', '8', '17']  # VGG19 的特定层
        self.layers = layers
        self.device = device

        # 加载预训练的 VGG19 模型
        self.vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        self.vgg.eval()  # 设置为评估模式
        self.vgg.to(device)

        # 冻结 VGG 参数
        for param in self.vgg.parameters():
            param.requires_grad = False

    def extract_features(self, image, model, layers):
        """提取指定层的特征"""
        features = []
        x = image
        for name, layer in model._modules.items():
            x = layer(x)
            if name in layers:
                features.append(x)
        return features

    def forward(self, gen_image, real_image):
        """
        计算感知损失

        Args:
            gen_image: 生成的图像 (B, C, H, W)
            real_image: 真实图像 (B, C, H, W)

        Returns:
            感知损失值
        """
        # 如果是灰度图，需要转换为 RGB (VGG 需要 3 通道输入)
        if gen_image.size(1) == 1:
            gen_image = gen_image.repeat(1, 3, 1, 1)
        if real_image.size(1) == 1:
            real_image = real_image.repeat(1, 3, 1, 1)

        # 提取生成图像和真实图像的特征
        gen_features = self.extract_features(gen_image, self.vgg, self.layers)
        real_features = self.extract_features(real_image, self.vgg, self.layers)

        # 计算感知损失 (L2 损失)
        loss = 0
        for gf, rf in zip(gen_features, real_features):
            loss += F.mse_loss(gf, rf)

        return loss
