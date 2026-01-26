import torch
import os

import config as cfg
from models import D
from dataset import get_dataloaders


def test_model(checkpoint_path, test_loader, dataset):
    """
    在测试集上评估模型

    Args:
        checkpoint_path: 模型文件路径
        test_loader: 测试集 DataLoader
        dataset: 完整数据集（用于获取类别名称）
    """
    # 加载模型
    print(f"正在加载模型: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=cfg.device)

    num_classes = len(dataset.classes)
    D_net = D(cfg.c_dim, cfg.df_dim, num_classes, cfg.s_h16, cfg.s_w16).to(cfg.device)
    D_net.load_state_dict(checkpoint['D_net_state_dict'])

    print(f"成功加载最佳模型 (Epoch {checkpoint.get('epoch', 'N/A')}, Val Acc: {checkpoint.get('val_acc', 'N/A'):.4f})")

    # 切换到评估模式
    D_net.eval()

    # 测试集评估
    test_correct = 0
    test_total = 0
    class_correct = [0.0 for _ in range(num_classes)]
    class_total = [0.0 for _ in range(num_classes)]

    with torch.no_grad():
        for t_data, t_labels in test_loader:
            t_data = t_data.to(cfg.device)
            t_labels = t_labels.to(cfg.device)

            _, t_logits = D_net(t_data)

            preds = torch.argmax(t_logits, dim=1)

            # 总精度计算
            test_correct += (preds == t_labels).float().sum().item()
            test_total += t_labels.size(0)

            # 分类别精度计算
            c = (preds == t_labels)
            for i in range(t_labels.size(0)):
                label = t_labels[i].item()
                class_correct[label] += c[i].item()
                class_total[label] += 1

    final_test_acc = test_correct / test_total

    print("=" * 50)
    print(f"最终测试集准确率 (Test Accuracy): {final_test_acc:.2%}")
    print("=" * 50)
    print("分类别准确率:")

    # 获取类别名称
    classes_names = dataset.classes if hasattr(dataset, 'classes') else [str(i) for i in range(num_classes)]

    for i in range(num_classes):
        if class_total[i] > 0:
            acc = 100 * class_correct[i] / class_total[i]
            print(f"  类别 {classes_names[i]}: {acc:.2f}% ({int(class_correct[i])}/{int(class_total[i])})")
        else:
            print(f"  类别 {classes_names[i]}: N/A (无样本)")

    print("=" * 50)


def main():
    """主函数：加载数据集和模型，进行测试"""
    print("=" * 50)
    print("开始最终测试 (使用测试集)")
    print("=" * 50)

    # 加载数据集
    train_loader, val_loader, test_loader, dataset = get_dataloaders(
        cfg.data_PATH, cfg.batch_size, cfg.workers, cfg.in_h, cfg.in_w
    )

    # 加载最佳模型
    best_model_path = os.path.join(cfg.log_PATH, "best_model_modulation.pth")
    if not os.path.exists(best_model_path):
        print(f"错误：未找到最佳模型文件 {best_model_path}")
        print("请先运行训练脚本 train.py")
        return

    # 测试模型
    test_model(best_model_path, test_loader, dataset)


if __name__ == "__main__":
    main()
