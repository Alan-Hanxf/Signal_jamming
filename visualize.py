import torch
import matplotlib.pyplot as plt
import os


def plot_accuracy_from_checkpoint(model_path, save_path):
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found.")
        return

    checkpoint = torch.load(model_path, map_location='cpu')

    if 'accuracy_history' in checkpoint:
        acc_history = checkpoint['accuracy_history']
        real_acc = acc_history['real_acc']
        fake_acc = acc_history['fake_acc']
    elif 'acc_history' in checkpoint:
        acc_history = checkpoint['acc_history']
        real_acc = acc_history['real']
        fake_acc = acc_history['fake']
    else:
        print("No accuracy data found in checkpoint.")
        return

    epochs = range(1, len(real_acc) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, real_acc, label='D Accuracy (Real Data)', color='blue')
    plt.plot(epochs, fake_acc, label='G Accuracy (Fake Data)', color='orange')

    plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='Chance Level')
    plt.title('Training Accuracy Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.savefig(save_path)
    print(f"Plot saved to: {save_path}")
    plt.show()


def export_to_txt(model_path, txt_path):
    checkpoint = torch.load(model_path, map_location='cpu')
    acc_history = checkpoint.get('accuracy_history', checkpoint.get('acc_history', {}))
    real_acc = acc_history.get('real_acc', acc_history.get('real', []))
    fake_acc = acc_history.get('fake_acc', acc_history.get('fake', []))

    with open(txt_path, 'w') as f:
        f.write("Epoch\tReal_Acc\tFake_Acc\n")
        for i, (r, f_acc) in enumerate(zip(real_acc, fake_acc)):
            f.write(f"{i + 1}\t{r:.6f}\t{f_acc:.6f}\n")
    print(f"Data exported to: {txt_path}")


if __name__ == "__main__":
    # 使用示例
    # model_file = '/root/autodl-tmp/cvl-gan-final.pth'
    # plot_accuracy_from_checkpoint(model_file, 'training_plot.png')
    pass