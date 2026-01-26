import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import os

import config as cfg
from models import G, D


def load_checkpoint(checkpoint_path):
    """
    加载训练好的模型

    Args:
        checkpoint_path: 模型文件路径

    Returns:
        D_net, G_net
    """
    checkpoint = torch.load(checkpoint_path, map_location=cfg.device)

    # 初始化模型
    D_net = D(cfg.c_dim, cfg.df_dim, cfg.num_classes, cfg.s_h16, cfg.s_w16).to(cfg.device)
    G_net = G(cfg.latent_size, cfg.num_classes, cfg.gf_dim, cfg.c_dim, cfg.s_h16, cfg.s_w16).to(cfg.device)

    # 加载权重
    D_net.load_state_dict(checkpoint['D_net_state_dict'])
    G_net.load_state_dict(checkpoint['G_net_state_dict'])

    D_net.eval()
    G_net.eval()

    print("模型加载成功")
    return D_net, G_net


def predict_modulation(image_path, D_net):
    """
    识别图像的调制方式

    Args:
        image_path: 图像路径
        D_net: 判别器模型

    Returns:
        predicted_class_index: 预测的类别索引
        confidence: 预测的置信度
    """
    # 数据转换
    transform_test = transforms.Compose([
        transforms.Resize((cfg.in_h, cfg.in_w)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
        transforms.Grayscale(num_output_channels=1),
    ])

    # 加载图像
    test_image_raw = Image.open(image_path)
    test_tensor = transform_test(test_image_raw).to(cfg.device)
    test_input = test_tensor.unsqueeze(0)  # 添加批次维度 [1, C, H, W]

    with torch.no_grad():
        _, class_logits = D_net(test_input)
        # 将 Logits 转换为概率分布
        class_probabilities = F.softmax(class_logits, dim=1)
        # 获取最高概率的索引
        predicted_class_index = torch.argmax(class_probabilities, dim=1).item()
        confidence = class_probabilities[0, predicted_class_index].item()

    return predicted_class_index, confidence


def generate_conditional_sample(G_net, target_class_index, save_path=None):
    """
    条件生成指定类别的样本

    Args:
        G_net: 生成器模型
        target_class_index: 目标类别索引
        save_path: 保存路径（可选）

    Returns:
        generated_image_np: 生成的图像（numpy 数组）
    """
    # 生成随机噪声
    z_noise = torch.randn(1, cfg.latent_size, device=cfg.device)

    # 创建目标条件 (One-Hot)
    target_condition = torch.zeros(1, cfg.num_classes, device=cfg.device)
    target_condition[0, target_class_index] = 1.0

    with torch.no_grad():
        # 生成图像
        generated_image_tensor = G_net(z_noise, target_condition)

        # 移除批次维度
        generated_image = generated_image_tensor.squeeze(0).cpu()

    # 反归一化 [-1, 1] -> [0, 1]
    generated_image_unnormalized = generated_image * 0.5 + 0.5

    # 转换为 NumPy 数组
    generated_image_np = generated_image_unnormalized.permute(1, 2, 0).numpy()
    generated_image_np = np.squeeze(generated_image_np)  # 如果是灰度图

    # 可视化
    plt.figure(figsize=(4, 4))
    plt.axis("off")
    plt.title(f"Generated Signal - Class {target_class_index}")
    plt.imshow(generated_image_np, cmap='gray')

    # 保存图像
    if save_path:
        from torchvision.transforms import ToPILImage
        unloader = ToPILImage()
        pil_img = unloader(generated_image_unnormalized)
        pil_img.save(save_path)
        print(f"生成的图像已保存到: {save_path}")

    plt.show()

    return generated_image_np


def main():
    """示例：加载模型并进行推理"""
    # 加载模型
    checkpoint_path = os.path.join(cfg.log_PATH, "best_model_modulation.pth")
    if not os.path.exists(checkpoint_path):
        print(f"模型文件不存在: {checkpoint_path}")
        return

    D_net, G_net = load_checkpoint(checkpoint_path)

    # 示例 1: 识别调制方式
    test_image_path = "/root/output_imag.png"  # 替换为实际路径
    if os.path.exists(test_image_path):
        predicted_class, confidence = predict_modulation(test_image_path, D_net)
        print(f"预测类别: {predicted_class}, 置信度: {confidence:.4f}")

        # 示例 2: 生成相同类别的样本
        save_path = os.path.join(cfg.log_PATH, f"generated_class_{predicted_class}.png")
        generate_conditional_sample(G_net, predicted_class, save_path)
    else:
        print(f"测试图像不存在: {test_image_path}")


if __name__ == "__main__":
    main()
