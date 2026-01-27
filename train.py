import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import os

import config as cfg
from models import G, D, VAE_Encoder
from dataset import get_dataloaders
from utils import weights_init, calculate_accuracy, reparameterize
from loss import PerceptualLoss


def main():
    # 确保日志目录存在
    if not os.path.exists(cfg.log_PATH):
        os.makedirs(cfg.log_PATH)

    # 加载数据集
    train_loader, val_loader, test_loader, dataset = get_dataloaders(
        cfg.data_PATH, cfg.batch_size, cfg.workers, cfg.in_h, cfg.in_w
    )

    # 获取类别数
    num_classes = len(dataset.classes)
    print(f"类别数: {num_classes}")

    # 初始化模型
    G_net = G(cfg.latent_size, num_classes, cfg.gf_dim, cfg.c_dim, cfg.s_h16, cfg.s_w16).to(cfg.device)
    D_net = D(cfg.c_dim, cfg.df_dim, num_classes, cfg.s_h16, cfg.s_w16).to(cfg.device)
    vae_encoder = VAE_Encoder(cfg.input_dim, cfg.hidden_dim, cfg.latent_size).to(cfg.device)

    # 权重初始化
    print(G_net.apply(weights_init))
    print(D_net.apply(weights_init))

    # 优化器（使用新的学习率和权重衰减）
    G_optimizer = optim.Adam(G_net.parameters(), lr=cfg.lr_g, betas=(cfg.beta1, cfg.beta2), weight_decay=cfg.weight_decay)
    D_optimizer = optim.Adam(D_net.parameters(), lr=cfg.lr_d, betas=(cfg.beta1, cfg.beta2), weight_decay=cfg.weight_decay)

    # 学习率调度器
    if cfg.use_scheduler:
        G_scheduler = optim.lr_scheduler.StepLR(G_optimizer, step_size=cfg.scheduler_step_size, gamma=cfg.scheduler_gamma)
        D_scheduler = optim.lr_scheduler.StepLR(D_optimizer, step_size=cfg.scheduler_step_size, gamma=cfg.scheduler_gamma)

    # 损失函数
    criterion_lsgan = nn.MSELoss()
    criterion_class = nn.CrossEntropyLoss()
    perceptual_loss = PerceptualLoss(cfg.device)

    # 固定噪声用于可视化
    fixed_noise = torch.randn(cfg.batch_size, cfg.latent_size, device=cfg.device)
    fixed_class_labels = torch.zeros(cfg.batch_size, num_classes, device=cfg.device)
    fixed_class_labels[:, 0] = 1  # 假设固定生成第0类

    # 最佳模型跟踪
    best_val_acc = 0.0
    best_epoch = 0
    saved_epochs = set()

    # 早停机制
    patience_counter = 0

    # 记录列表
    all_D_acc_real_train = []
    all_D_acc_real_val = []

    print("开始训练...")

    # 训练循环
    for ep in range(cfg.epochs):
        # ===========================
        #      阶段 1: 训练 (Train)
        # ===========================
        D_net.train()
        G_net.train()
        vae_encoder.train()

        epoch_acc_real_sum = 0.0
        epoch_acc_fake_sum = 0.0
        num_batches = 0

        for i, (data, labels) in enumerate(train_loader):
            num_batches += 1
            b_size = data.shape[0]

            data = data.to(cfg.device)
            real_class_labels = labels.to(cfg.device)

            # 转换为 One-Hot
            real_one_hot = F.one_hot(real_class_labels, num_classes=num_classes).float().to(cfg.device)

            # 标签定义 (LSGAN)
            a = torch.ones(b_size, 1).to(cfg.device)
            b = torch.zeros(b_size, 1).to(cfg.device)
            c = torch.ones(b_size, 1).to(cfg.device)

            # =======================
            #   1. 判别器 D 训练
            # =======================
            D_net.zero_grad()

            # 1.1 Real Data
            D_real_source, D_real_class = D_net(data)
            loss_D_real_source = 0.5 * criterion_lsgan(D_real_source, a)
            loss_D_real_class = criterion_class(D_real_class, real_class_labels)

            # 记录训练集分类精度
            acc_D_real = calculate_accuracy(D_real_class, real_class_labels)
            epoch_acc_real_sum += acc_D_real

            loss_D_real = loss_D_real_source + loss_D_real_class
            loss_D_real.backward()

            # 1.2 Fake Data (通过 VAE-GAN 生成)
            data_reshaped = data.view(data.size(0), -1)
            mu, logvar = vae_encoder(data_reshaped)
            z = reparameterize(mu, logvar)

            fake_data = G_net(z, real_one_hot)
            D_fake_source, D_fake_class = D_net(fake_data.detach())  # Detach G

            loss_D_fake_source = 0.5 * criterion_lsgan(D_fake_source, b)
            loss_D_fake_source.backward()

            # 梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(D_net.parameters(), cfg.max_grad_norm)

            loss_D = loss_D_real_source + loss_D_real_class + loss_D_fake_source
            D_optimizer.step()

            # =======================
            #   2. 生成器 G 训练
            # =======================
            G_net.zero_grad()

            # 重新生成 fake_data 用于更新 G (保留计算图)
            fake_data = G_net(z, real_one_hot)
            D_fake_source, D_fake_class = D_net(fake_data)

            # 2.1 Source Loss (骗过 D)
            loss_G_source = 0.5 * criterion_lsgan(D_fake_source, c)

            # 2.2 Classification Loss (保持类别一致性)
            loss_G_class = criterion_class(D_fake_class, real_class_labels)

            acc_G_fake = calculate_accuracy(D_fake_class, real_class_labels)
            epoch_acc_fake_sum += acc_G_fake

            # 2.3 Perceptual Loss
            p_loss = perceptual_loss(fake_data, data)

            generator_loss = loss_G_source + cfg.lambda_c * loss_G_class + cfg.lambda_p * p_loss

            generator_loss.backward()

            # 梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(G_net.parameters(), cfg.max_grad_norm)

            G_optimizer.step()

            # 打印部分 Batch 日志
            if (i + 1) % 50 == 0:
                print(f"Epoch [{ep}/{cfg.epochs}] Batch {i+1} | D Loss: {loss_D.item():.4f} | G Loss: {generator_loss.item():.4f}")

        # 计算 Epoch 平均训练精度
        avg_train_acc = epoch_acc_real_sum / num_batches
        all_D_acc_real_train.append(avg_train_acc)

        # ===========================
        #      阶段 2: 验证 (Validation)
        # ===========================
        D_net.eval()

        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for v_data, v_labels in val_loader:
                v_data = v_data.to(cfg.device)
                v_labels = v_labels.to(cfg.device)

                _, v_class_logits = D_net(v_data)

                preds = torch.argmax(v_class_logits, dim=1)
                val_correct += (preds == v_labels).float().sum().item()
                val_total += v_labels.size(0)

        current_val_acc = val_correct / val_total
        all_D_acc_real_val.append(current_val_acc)

        # ===========================
        #      阶段 3: 保存与日志
        # ===========================
        print(f"Epoch [{ep}/{cfg.epochs}] 完成 | 训练集精度: {avg_train_acc:.4f} | 验证集精度: {current_val_acc:.4f}")

        # 保存最佳模型和早停机制
        if current_val_acc > best_val_acc + cfg.min_delta:
            best_val_acc = current_val_acc
            best_epoch = ep
            patience_counter = 0  # 重置早停计数器
            print(f"--> 发现最佳模型 (Acc: {best_val_acc:.4f})，正在保存...")
            torch.save({
                'epoch': ep,
                'D_net_state_dict': D_net.state_dict(),
                'G_net_state_dict': G_net.state_dict(),
                'val_acc': best_val_acc
            }, os.path.join(cfg.log_PATH, "best_model_modulation.pth"))
        else:
            patience_counter += 1
            print(f"验证集精度未提升 ({patience_counter}/{cfg.patience})")

            # 早停检查
            if patience_counter >= cfg.patience:
                print(f"早停触发！验证集精度连续 {cfg.patience} 个 epoch 未提升")
                print(f"最佳验证集精度: {best_val_acc:.4f} (Epoch {best_epoch})")
                break

        # 定期保存 (Checkpoint)
        if ep in cfg.save_epochs:
            torch.save(D_net.state_dict(), os.path.join(cfg.log_PATH, f'model_epoch_{ep}.pth'))

        # 学习率调度
        if cfg.use_scheduler:
            G_scheduler.step()
            D_scheduler.step()
            if (ep + 1) % cfg.scheduler_step_size == 0:
                print(f"学习率已更新: G_lr={G_optimizer.param_groups[0]['lr']:.6f}, D_lr={D_optimizer.param_groups[0]['lr']:.6f}")

    print(f"训练结束。最佳验证集精度: {best_val_acc:.4f} (Epoch {best_epoch})")

    # 保存最终模型和精度历史
    torch.save({
        'D_net_state_dict': D_net.state_dict(),
        'G_net_state_dict': G_net.state_dict(),
        'accuracy_history': {
            'real_acc': all_D_acc_real_train,
            'val_acc': all_D_acc_real_val
        }
    }, os.path.join(cfg.log_PATH, f"final_model_{cfg.modelName}.pth"))


if __name__ == "__main__":
    main()
