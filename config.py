import torch
import os

# 路径设置
DATA_PATH = "ModRec_Dataset_PNG/Imag"
LOG_PATH = os.path.join(os.getcwd(), "CVL-GAN-tf-logs")
SAVE_DIR = '/root/autodl-tmp/'
if not os.path.exists(LOG_PATH): os.makedirs(LOG_PATH)

# 训练超参数
BATCH_SIZE = 16
WORKERS = 2
EPOCHS = 200
LR = 3e-4
BETAS = (0.5, 0.999)

# 网络架构参数
LATENT_SIZE = 1024
GF_DIM = 64
DF_DIM = 64
IN_H = 256
IN_W = 256
C_DIM = 1

# 硬件设置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MANUAL_SEED = 3734