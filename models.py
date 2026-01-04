import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import tconv_bn_layer, fc_bn_layer, conv_bn_layer

class G(nn.Module):
    def __init__(self, latent_size, num_classes, gf_dim, c_dim, s_h16, s_w16):
        super(G, self).__init__()
        self.gf_dim = gf_dim
        self.s_h16, self.s_w16 = s_h16, s_w16
        self.fc_bn = fc_bn_layer(latent_size + num_classes, s_h16 * s_w16 * gf_dim * 8)
        self.ups1 = tconv_bn_layer(gf_dim * 8, gf_dim * 4, 4, 2, 1)
        self.ups2 = tconv_bn_layer(gf_dim * 4, gf_dim * 2, 4, 2, 1)
        self.ups3 = tconv_bn_layer(gf_dim * 2, gf_dim, 4, 2, 1)
        self.ups4 = nn.ConvTranspose2d(gf_dim, c_dim, 4, 2, 1)

    def forward(self, x, labels):
        x = torch.cat([x, labels], 1)
        x = F.relu(self.fc_bn(x))
        x = x.view(-1, self.gf_dim * 8, self.s_h16, self.s_w16)
        x = F.relu(self.ups1(x))
        x = F.relu(self.ups2(x))
        x = F.relu(self.ups3(x))
        return torch.tanh(self.ups4(x))

class D(nn.Module):
    def __init__(self, c_dim, df_dim, num_classes, s_h16, s_w16):
        super(D, self).__init__()
        self.conv1 = nn.Conv2d(c_dim, df_dim, 4, 2, 1)
        self.conv2 = conv_bn_layer(df_dim, df_dim * 2, 4, 2, 1)
        self.conv3 = conv_bn_layer(df_dim * 2, df_dim * 4, 4, 2, 1)
        self.conv4 = conv_bn_layer(df_dim * 4, df_dim * 8, 4, 2, 1)
        flat_dim = df_dim * 8 * s_h16 * s_w16
        self.fc_source = nn.Linear(flat_dim, 1)
        self.fc_class = nn.Linear(flat_dim, num_classes)

    def forward(self, x):
        x = F.leaky_relu(self.conv1(x), 0.2)
        x = F.leaky_relu(self.conv2(x), 0.2)
        x = F.leaky_relu(self.conv3(x), 0.2)
        x = F.leaky_relu(self.conv4(x), 0.2)
        x = x.flatten(1)
        return self.fc_source(x), self.fc_class(x)

class VAE_Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_size):
        super(VAE_Encoder, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2_mu = nn.Linear(hidden_dim, latent_size)
        self.fc2_logvar = nn.Linear(hidden_dim, latent_size)

    def forward(self, x):
        h = F.relu(self.fc1(x))
        return self.fc2_mu(h), self.fc2_logvar(h)