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
