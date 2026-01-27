import torch
import torchvision.datasets as dset
import torchvision.transforms as transforms
from torch.utils.data import random_split


def get_dataloaders(data_path, batch_size, workers, in_h, in_w):
    """
    创建训练集、验证集和测试集的 DataLoader

    Args:
        data_path: 数据集路径
        batch_size: 批次大小
        workers: 数据加载线程数
        in_h: 图像高度
        in_w: 图像宽度

    Returns:
        train_loader, val_loader, test_loader, dataset
    """
    # 训练集数据增强（防止过拟合）
    train_transform = transforms.Compose([
        transforms.Resize((in_h, in_w)),
        transforms.Grayscale(num_output_channels=1),
        transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转
        transforms.RandomRotation(degrees=10),  # 随机旋转 ±10度
        transforms.ColorJitter(brightness=0.2, contrast=0.2),  # 亮度和对比度抖动
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    # 验证集和测试集不使用数据增强
    val_test_transform = transforms.Compose([
        transforms.Resize((in_h, in_w)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    # 创建完整数据集（先用验证集的 transform）
    full_dataset = dset.ImageFolder(root=data_path, transform=val_test_transform)

    # 计算拆分数量 (80% 训练, 10% 验证, 10% 测试)
    total_size = len(full_dataset)
    train_size = int(0.8 * total_size)
    val_size = int(0.1 * total_size)
    test_size = total_size - train_size - val_size

    # 随机拆分数据集
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size]
    )

    # 为训练集单独设置数据增强
    train_dataset.dataset = dset.ImageFolder(root=data_path, transform=train_transform)

    print(f"数据集拆分完成:")
    print(f"训练集: {len(train_dataset)} 张")
    print(f"验证集: {len(val_dataset)} 张")
    print(f"测试集: {len(test_dataset)} 张")

    # 创建三个独立的 DataLoader
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers
    )

    return train_loader, val_loader, test_loader, full_dataset
