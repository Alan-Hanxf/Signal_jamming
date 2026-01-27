import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def conv_bn_layer(in_channels, out_channels, kernel_size, stride=1, padding=0):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding),
        nn.BatchNorm2d(out_channels, momentum=0.1, eps=1e-5),
    )


def tconv_bn_layer(in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0):
    return nn.Sequential(
        nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding),
        nn.BatchNorm2d(out_channels, momentum=0.1, eps=1e-5),
    )


def tconv_layer(in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0):
    return nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)


def conv_layer(in_channels, out_channels, kernel_size, stride=1, padding=0):
    return nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)


def fc_layer(in_features, out_features):
    return nn.Linear(in_features, out_features)


def fc_bn_layer(in_features, out_features):
    return nn.Sequential(
        nn.Linear(in_features, out_features),
        nn.BatchNorm1d(out_features)
    )


# DCGAN Generator with Conditional Input
class G(nn.Module):
    def __init__(self, latent_size, num_classes, gf_dim, c_dim, s_h16, s_w16):
        super(G, self).__init__()
        self.input_dim = latent_size + num_classes
        self.gf_dim = gf_dim
        self.s_h16 = s_h16
        self.s_w16 = s_w16

        self.fc_bn_layer1 = fc_bn_layer(self.input_dim, s_h16 * s_w16 * gf_dim * 8)
        self.up_sample_layer2 = tconv_bn_layer(gf_dim * 8, gf_dim * 4, 4, stride=2, padding=1)
        self.up_sample_layer3 = tconv_bn_layer(gf_dim * 4, gf_dim * 2, 4, stride=2, padding=1)
        self.up_sample_layer4 = tconv_bn_layer(gf_dim * 2, gf_dim, 4, stride=2, padding=1)
        self.up_sample_layer5 = tconv_layer(gf_dim, c_dim, 4, stride=2, padding=1)
        self.tanh = nn.Tanh()

    def forward(self, x, labels):
        x = torch.cat([x, labels], 1)
        x = F.relu(self.fc_bn_layer1(x))
        x = x.view(-1, self.gf_dim * 8, self.s_h16, self.s_w16)
        x = F.relu(self.up_sample_layer2(x))
        x = F.relu(self.up_sample_layer3(x))
        x = F.relu(self.up_sample_layer4(x))
        x = self.tanh(self.up_sample_layer5(x))
        return x


# Improved Discriminator with Global Average Pooling
class D(nn.Module):
    def __init__(self, c_dim, df_dim, num_classes, s_h16, s_w16):
        super(D, self).__init__()

        # 共享特征提取器 (Shared Feature Extractor)
        self.down_sample_layer1 = conv_layer(c_dim, df_dim, 4, stride=2, padding=1)
        self.down_sample_layer2 = conv_bn_layer(df_dim, df_dim * 2, 4, stride=2, padding=1)
        self.down_sample_layer3 = conv_bn_layer(df_dim * 2, df_dim * 4, 4, stride=2, padding=1)
        self.down_sample_layer4 = conv_bn_layer(df_dim * 4, df_dim * 8, 4, stride=2, padding=1)

        # 使用全局平均池化代替 flatten
        self.global_pool = nn.AdaptiveAvgPool2d(1)  # 输出 (batch, df_dim*8, 1, 1)
        self.feature_dim = df_dim * 8  # 512 维，远小于之前的 131072

        # [分支 A] Source Output (Real/Fake 判别) - 简化版
        self.disc_head = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 1)
        )

        # [分支 B] Classification Output (调制分类) - 增强版
        self.aux_head = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # 共享特征提取
        x = F.leaky_relu(self.down_sample_layer1(x), 0.2)
        x = F.leaky_relu(self.down_sample_layer2(x), 0.2)
        x = F.leaky_relu(self.down_sample_layer3(x), 0.2)
        x = F.leaky_relu(self.down_sample_layer4(x), 0.2)

        # 全局平均池化
        x = self.global_pool(x)  # (batch, 512, 1, 1)
        x = x.flatten(1)  # (batch, 512)

        # 独立任务输出
        source_output = self.disc_head(x)  # Real/Fake Logits
        class_output = self.aux_head(x)    # Class Logits

        return source_output, class_output


# VAE Encoder 网络定义
class VAE_Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_size):
        super(VAE_Encoder, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2_mu = nn.Linear(hidden_dim, latent_size)
        self.fc2_logvar = nn.Linear(hidden_dim, latent_size)

    def forward(self, x):
        h = F.relu(self.fc1(x))
        mu = self.fc2_mu(h)
        logvar = self.fc2_logvar(h)
        return mu, logvar
