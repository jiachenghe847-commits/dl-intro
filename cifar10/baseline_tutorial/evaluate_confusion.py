"""用 cifar10_tutorial.py 训练好的模型（cifar_net.pt）在测试集上算混淆矩阵，看哪些类别最容易搞混。"""
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from torchvision.transforms import v2

from cifar10_tutorial import CKPT_DIR, DATA_DIR, FIG_DIR, Net, classes

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    testset = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=500, shuffle=False)

    net = Net().to(device)
    net.load_state_dict(torch.load(CKPT_DIR / "cifar_net.pt", weights_only=True))
    net.eval()

    true, pred = [], []
    with torch.no_grad():
        for images, labels in testloader:
            true.append(labels.numpy())
            pred.append(net(images.to(device)).argmax(1).cpu().numpy())
    true, pred = np.concatenate(true), np.concatenate(pred)

    print(f"测试集准确率: {accuracy_score(true, pred):.2%}")
    cm = confusion_matrix(true, pred)
    print("混淆矩阵（行 = 真实类别，列 = 模型的回答）：")
    print("       " + " ".join(f"{c[:5]:>5}" for c in classes))
    for name, row in zip(classes, cm):
        print(f"{name:>6} " + " ".join(f"{v:5d}" for v in row))

    # 最常见的 5 种错误
    off = cm.copy()
    np.fill_diagonal(off, 0)
    print("\n最常见的 5 种错误：")
    for flat in off.flatten().argsort()[::-1][:5]:
        r, c = divmod(flat, 10)
        print(f"  把 {classes[r]} 认成 {classes[c]}：{off[r, c]} 次")

    # 每一类被认成什么最多
    print("\n每个类别最常被认成：")
    for r in range(10):
        c = off[r].argmax()
        print(f"  {classes[r]:5} → {classes[c]:5}（{off[r, c]} 次）")

    ConfusionMatrixDisplay(cm, display_labels=classes).plot(cmap="Blues", colorbar=False, xticks_rotation=45)
    plt.xlabel("模型的回答")
    plt.ylabel("真实类别")
    plt.title(f"CIFAR-10 教程网络的混淆矩阵（准确率 {accuracy_score(true, pred):.2%}）")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "confusion_matrix.png", dpi=100)
    print("\n混淆矩阵图已保存到 confusion_matrix.png")
    plt.show()


if __name__ == "__main__":
    main()
