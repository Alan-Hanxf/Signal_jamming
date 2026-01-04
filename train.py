import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils
from torchvision import transforms
import config as cfg
from models import G, D, VAE_Encoder
from dataset import get_dataloader
from utils import weights_init, batch_transform_inverse, reparameterize
from loss import PerceptualLoss
import os


def main():
    # 数据加载
    dataloader, num_classes = get_dataloader(cfg.DATA_PATH, cfg.BATCH_SIZE, cfg.WORKERS, cfg.IN_H, cfg.IN_W)
    s_h16, s_w16 = cfg.IN_H // 16, cfg.IN_W // 16

    # 初始化
    g_net = G(cfg.LATENT_SIZE, num_classes, cfg.GF_DIM, cfg.C_DIM, s_h16, s_w16).to(cfg.DEVICE)
    d_net = D(cfg.C_DIM, cfg.DF_DIM, num_classes, s_h16, s_w16).to(cfg.DEVICE)
    vae_enc = VAE_Encoder(cfg.IN_H * cfg.IN_W, 8000, cfg.LATENT_SIZE).to(cfg.DEVICE)

    g_net.apply(weights_init);
    d_net.apply(weights_init)

    # 优化器
    g_opt = torch.optim.Adam(g_net.parameters(), lr=cfg.LR, betas=cfg.BETAS)
    d_opt = torch.optim.Adam(d_net.parameters(), lr=cfg.LR, betas=cfg.BETAS)

    criterion_lsgan = nn.MSELoss()
    criterion_class = nn.CrossEntropyLoss()
    p_loss_fn = PerceptualLoss(cfg.DEVICE)

    # 固定噪声用于采样保存图片
    fixed_noise = torch.randn(cfg.BATCH_SIZE, cfg.LATENT_SIZE, device=cfg.DEVICE)
    fixed_labels_int = torch.arange(num_classes).repeat(cfg.BATCH_SIZE // num_classes + 1)[:cfg.BATCH_SIZE].to(
        cfg.DEVICE)
    fixed_onehot = F.one_hot(fixed_labels_int, num_classes=num_classes).float()

    all_real_acc, all_fake_acc = [], []
    transform_to_pil = transforms.ToPILImage()

    for epoch in range(cfg.EPOCHS):
        epoch_acc_real, epoch_acc_fake = 0, 0

        for i, (data, labels) in enumerate(dataloader):
            b_size = data.size(0)
            data, labels = data.to(cfg.DEVICE), labels.to(cfg.DEVICE)
            one_hot = F.one_hot(labels, num_classes=num_classes).float()

            # --- D 训练 ---
            d_net.zero_grad()
            src_real, cls_real = d_net(data)
            errD_real = 0.5 * criterion_lsgan(src_real, torch.ones_like(src_real)) + criterion_class(cls_real, labels)

            # 统计真图识别精度
            acc_real = (torch.argmax(cls_real, 1) == labels).float().mean()
            epoch_acc_real += acc_real.item()

            mu, logvar = vae_enc(data.view(b_size, -1))
            z = reparameterize(mu, logvar)
            fake = g_net(z, one_hot)
            src_fake, _ = d_net(fake.detach())
            errD_fake = 0.5 * criterion_lsgan(src_fake, torch.zeros_like(src_fake))

            (errD_real + errD_fake).backward();
            d_opt.step()

            # --- G 训练 ---
            g_net.zero_grad()
            src_fake_g, cls_fake_g = d_net(fake)
            errG_src = 0.5 * criterion_lsgan(src_fake_g, torch.ones_like(src_fake_g))
            errG_cls = criterion_class(cls_fake_g, labels)
            errG_per = 0.01 * p_loss_fn(fake, data)

            # 统计假图分类精度
            acc_fake = (torch.argmax(cls_fake_g, 1) == labels).float().mean()
            epoch_acc_fake += acc_fake.item()

            (errG_src + errG_cls + errG_per).backward();
            g_opt.step()

            # 每 50 步打印一次
            if i % 50 == 0:
                print(f"[{epoch}/{cfg.EPOCHS}][{i}/{len(dataloader)}] Acc_R: {acc_real:.2%} Acc_F: {acc_fake:.2%}")

            # --- 图片保存逻辑 ---
            if (epoch % 5 == 0 and i == 50) or (epoch == 0 and i == 0):
                with torch.no_grad():
                    # 使用固定噪声生成测试图片
                    samples = g_net(fixed_noise, fixed_onehot).detach().cpu()
                    # 反归一化处理
                    samples = batch_transform_inverse(samples)
                    grid = vutils.make_grid(samples[:64], padding=2, normalize=False)
                    save_path = os.path.join(cfg.LOG_PATH, f"epoch_{epoch}_sample.png")
                    transform_to_pil(grid).save(save_path)
                    print(f"Sample saved: {save_path}")

        all_real_acc.append(epoch_acc_real / len(dataloader))
        all_fake_acc.append(epoch_acc_fake / len(dataloader))

    # 保存最终模型及精度历史
    torch.save({
        'G_state': g_net.state_dict(),
        'D_state': d_net.state_dict(),
        'acc_history': {'real': all_real_acc, 'fake': all_fake_acc}
    }, os.path.join(cfg.SAVE_DIR, "cvl-gan-final.pth"))


if __name__ == "__main__":
    main()