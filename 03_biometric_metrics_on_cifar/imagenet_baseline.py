"""第 5 天的对照：不做微调、只用 ImageNet 预训练权重的 ResNet-18，rank-1 是多少

用来回答：CIFAR-100 上的识别能力，有多少来自 ImageNet 预训练，有多少来自在 CIFAR-10 上的微调。
协议和第 3、5 天相同：每类 10 张做模板，其余做 probe，10 个随机种子取平均。特征不保存，用完就丢。

Usage (from the repository root):
    python 03_biometric_metrics_on_cifar/imagenet_baseline.py

输出：results/imagenet_baseline.txt
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import models
from torchvision.transforms import v2

from identification import N_ENROLL, REPEATS, run_once

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"

sys.path.insert(0, str(HERE.parent / "02_cifar10_resnet18_finetune" / "resnet18"))
from resnet18_finetune import DATA_DIR, IMAGENET_MEAN, IMAGENET_STD, batch_size  # noqa: E402


def extract(model, dataset_cls, device):
    """和微调模型完全相同的预处理（放大到 224），返回 L2 归一化后的特征和标签"""
    transform = v2.Compose([v2.ToImage(), v2.Resize(224), v2.ToDtype(torch.float32, scale=True),
                            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    testset = dataset_cls(root=DATA_DIR, train=False, download=True, transform=transform)
    loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=4)
    feats, labels = [], []
    with torch.no_grad():
        for images, y in loader:
            feats.append(F.normalize(model(images.to(device)), dim=1).cpu())
            labels.append(y)
    return torch.cat(feats).numpy(), torch.cat(labels).numpy()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)     # 只有 ImageNet 权重，没有微调
    model.fc = nn.Identity()
    model = model.to(device).eval()

    lines = [f"ImageNet-only ResNet-18 (no fine-tuning), 224x224; {N_ENROLL} images per class enrolled, {REPEATS} random splits", ""]
    for name, dataset_cls in (("CIFAR-100", torchvision.datasets.CIFAR100), ("CIFAR-10", torchvision.datasets.CIFAR10)):
        feats, labels = extract(model, dataset_cls, device)
        cmcs = np.stack([run_once(feats, labels, N_ENROLL, seed)[0] for seed in range(REPEATS)])
        mean, std = cmcs.mean(axis=0), cmcs.std(axis=0)
        lines.append(f"{name}: rank-1 {mean[0]:.2%} ± {std[0]:.2%}, rank-5 {mean[4]:.2%}, rank-10 {mean[9]:.2%}")
    print("\n".join(lines))
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "imagenet_baseline.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
