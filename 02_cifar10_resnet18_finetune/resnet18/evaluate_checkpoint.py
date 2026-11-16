"""Evaluate a saved ResNet-18 checkpoint on the CIFAR-10 test set, without training.

Usage (from the repository root):
    python 02_cifar10_resnet18_finetune/resnet18/evaluate_checkpoint.py          # checkpoints/best_224.pth
    python 02_cifar10_resnet18_finetune/resnet18/evaluate_checkpoint.py 32       # checkpoints/best_32.pth

用法：把下载的权重文件放进 02_cifar10_resnet18_finetune/resnet18/checkpoints/，然后运行上面的命令，
只做一次测试，不训练，用来验证报告里的测试准确率。
"""
import sys

import torch
import torch.nn as nn
import torchvision
from torchvision import models
from torchvision.transforms import v2

from resnet18_finetune import CKPT_DIR, DATA_DIR, IMAGENET_MEAN, IMAGENET_STD, batch_size, classes, evaluate


def main():
    img_size = int(sys.argv[1]) if len(sys.argv) > 1 else 224
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = CKPT_DIR / f"best_{img_size}.pth"
    print(f"设备: {device}   输入尺寸: {img_size}   权重: {ckpt}")

    # 预处理必须和训练时完全一样
    steps = [v2.ToImage()]
    if img_size != 32:
        steps.append(v2.Resize(img_size))
    steps += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    testset = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False, download=True,
                                           transform=v2.Compose(steps))
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=4)

    # 先按同样的结构建好网络（不需要再下载 ImageNet 权重），再装入保存的参数
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model = model.to(device)

    test_loss, test_acc, y_true, y_pred = evaluate(model, testloader, nn.CrossEntropyLoss(), device)
    print(f"测试集准确率: {test_acc:.2%}   测试集 loss: {test_loss:.4f}")
    for k, name in enumerate(classes):
        mask = y_true == k
        print(f"  {name:5s} {(y_pred[mask] == k).float().mean().item():.1%}")


if __name__ == "__main__":
    main()
