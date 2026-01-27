import torch
import random
import os

# 路径设置
data_PATH = "/root/autodl-tmp/-6dB/Imag"
log_PATH = os.path.join(os.getcwd(), "./autodl-tmp/cvl-gan-tf-logs-10dB")
modelName = "CVL-GAN-imag-10dB"

# 训练超参数
batch_size = 32
workers = 2
epochs = 100

# 优化器参数
lr_g = 1e-4  # 降低生成器学习率（原来 3e-4）
lr_d = 1e-4  # 降低判别器学习率（原来 3e-4）
beta1 = 0.5
beta2 = 0.999
weight_decay = 1e-4  # 添加权重衰减（L2正则化）

# 梯度裁剪
max_grad_norm = 1.0  # 防止梯度爆炸

# 早停参数
patience = 15  # 验证集精度连续15个epoch不提升则停止
min_delta = 0.001  # 最小改进阈值

# 网络架构参数
latent_size = 1024
gf_dim = 64
df_dim = 64
in_h = 256
in_w = 256
c_dim = 1

# CGAN/Classification GAN 参数
num_classes = 6  # 调制方式类别数

# 硬件设置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 随机种子
manualSeed = 3734
print("Random Seed: ", manualSeed)
random.seed(manualSeed)
torch.manual_seed(manualSeed)

# 计算下采样后的尺寸
s_h16 = in_h // 16
s_w16 = in_w // 16

# VAE Encoder 参数
input_dim = in_h * in_w  # 65536
hidden_dim = 8000

# 训练策略参数
save_epochs = [185, 195]  # 需要额外保存的 epoch

# 学习率调度器参数
use_scheduler = True
scheduler_step_size = 20  # 每20个epoch降低学习率
scheduler_gamma = 0.5  # 学习率衰减因子

# 损失函数权重
lambda_p = 0.005  # 感知损失权重（降低，原来 0.01）
lambda_c = 1.0  # 分类损失权重
