import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import config as cfg
from models import G, D


def load_checkpoint(path, model_type='D'):
    checkpoint = torch.load(path, map_location=cfg.DEVICE)
    if model_type == 'D':
        model = D(cfg.C_DIM, cfg.DF_DIM, cfg.NUM_CLASSES, cfg.IN_H // 16, cfg.IN_W // 16).to(cfg.DEVICE)
        model.load_state_dict(checkpoint['D_state_dict'] if 'D_state_dict' in checkpoint else checkpoint)
    else:
        model = G(cfg.LATENT_SIZE, cfg.NUM_CLASSES, cfg.GF_DIM, cfg.C_DIM, cfg.IN_H // 16, cfg.IN_W // 16).to(
            cfg.DEVICE)
        model.load_state_dict(checkpoint['G_state_dict'] if 'G_state_dict' in checkpoint else checkpoint)
    model.eval()
    return model


def predict_modulation(image_path, model):
    transform = transforms.Compose([
        transforms.Resize((cfg.IN_H, cfg.IN_W)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
        transforms.Grayscale(num_output_channels=1),
    ])

    img = Image.open(image_path)
    img_tensor = transform(img).unsqueeze(0).to(cfg.DEVICE)

    with torch.no_grad():
        _, class_logits = model(img_tensor)
        probs = F.softmax(class_logits, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()

    return pred_idx, probs[0][pred_idx].item()


def generate_conditional_sample(model, class_idx):
    z = torch.randn(1, cfg.LATENT_SIZE, device=cfg.DEVICE)
    label = torch.zeros(1, cfg.NUM_CLASSES, device=cfg.DEVICE)
    label[0, class_idx] = 1.0

    with torch.no_grad():
        fake_img = model(z, label).squeeze(0).cpu()
        # 反归一化
        fake_img = fake_img * 0.5 + 0.5

    plt.imshow(fake_img.squeeze(), cmap='gray')
    plt.title(f"Generated Class: {class_idx}")
    plt.show()


if __name__ == "__main__":
    # 示例：加载判别器识别
    # d_model = load_checkpoint('/root/autodl-tmp/cvl-gan-final.pth', 'D')
    # idx, conf = predict_modulation('test_signal.png', d_model)
    # print(f"Predicted Class: {idx} with confidence {conf:.2f}")
    pass