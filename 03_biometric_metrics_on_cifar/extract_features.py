"""第 2 天：把微调好的 ResNet-18 改成特征提取器，提取测试集每张图的特征向量（模板）

Usage (from the repository root):
    python 03_biometric_metrics_on_cifar/extract_features.py               # CIFAR-10，用 best_224.pth（主实验）
    python 03_biometric_metrics_on_cifar/extract_features.py 32            # CIFAR-10，用 best_32.pth（第 4 天的对比实验）
    python 03_biometric_metrics_on_cifar/extract_features.py 224 cifar100  # CIFAR-100（第 5 天，模型没见过的类别，不训练）
    python 03_biometric_metrics_on_cifar/extract_features.py 32 cifar100

输出在 03_biometric_metrics_on_cifar/features/（文件较大，不提交到 git，运行本脚本即可重新生成）：
  feats_test_{尺寸}.npy      CIFAR-10，形状 (10000, 512)，每张图一个 512 维特征，已做 L2 归一化
  labels_test_{尺寸}.npy     CIFAR-10，形状 (10000,)，每张图的类别 0~9
  feats_cifar100_{尺寸}.npy  CIFAR-100，形状同上
  labels_cifar100_{尺寸}.npy CIFAR-100，每张图的类别 0~99
  preds_cifar100_{尺寸}.npy  CIFAR-100，原来的 fc 把每张图判成 CIFAR-10 的哪一类（0~9）

需要先把 best_224.pth / best_32.pth 放进 02_cifar10_resnet18_finetune/resnet18/checkpoints/（见仓库 README）。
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

HERE = Path(__file__).parent                     # ...\forpython\03_biometric_metrics_on_cifar
FEAT_DIR = HERE / "features"                     # 特征和标签存在这里

# 直接借用上一个项目里的常量（数据位置、权重位置、ImageNet 均值和标准差），保证预处理和训练时完全一样
sys.path.insert(0, str(HERE.parent / "02_cifar10_resnet18_finetune" / "resnet18"))
from resnet18_finetune import CKPT_DIR, DATA_DIR, IMAGENET_MEAN, IMAGENET_STD, batch_size, classes  # noqa: E402


def build_extractor(img_size, device):
    """建好网络、装入微调后的权重，再把分类层换掉。返回特征提取器和原来的分类层 fc"""
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)     # 第 1 步：先建成和训练时一样的结构（fc 是 512 → 10）
    model.load_state_dict(torch.load(CKPT_DIR / f"best_{img_size}.pth", map_location=device, weights_only=True))
    fc = model.fc                                      # 把训练好的分类层留一份，只用来检查（见下面）
    model.fc = nn.Identity()                           # 第 2 步：分类层换成"原样输出"，模型输出就变成 512 维特征
    # 顺序不能反：如果先换成 Identity 再加载，权重文件里的 fc.weight、fc.bias 找不到地方放，会报错
    return model.to(device).eval(), fc.to(device).eval()


def main():
    img_size = int(sys.argv[1]) if len(sys.argv) > 1 else 224
    dataset = sys.argv[2] if len(sys.argv) > 2 else "cifar10"
    is_cifar10 = dataset == "cifar10"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}   数据集: {dataset}   输入尺寸: {img_size}   权重: best_{img_size}.pth")

    # 预处理必须和训练时完全一样（和 evaluate_checkpoint.py 相同）
    steps = [v2.ToImage()]
    if img_size != 32:
        steps.append(v2.Resize(img_size))
    steps += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    dataset_cls = torchvision.datasets.CIFAR10 if is_cifar10 else torchvision.datasets.CIFAR100
    testset = dataset_cls(root=DATA_DIR, train=False, download=True, transform=v2.Compose(steps))
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=4)

    model, fc = build_extractor(img_size, device)

    feats, labels, preds = [], [], []
    with torch.no_grad():                              # 只做前向，不求梯度
        for images, y in testloader:
            images = images.to(device)
            f = model(images)                          # (批大小, 512)：去掉分类层后的输出
            preds.append(fc(f).argmax(1).cpu())        # 把特征再送进原来的 fc，得到它判成 CIFAR-10 的哪一类
            f = F.normalize(f, dim=1)                  # L2 归一化：每个向量除以自己的长度，长度都变成 1
            feats.append(f.cpu())
            labels.append(y)
    feats = torch.cat(feats).numpy()                   # (10000, 512)
    labels = torch.cat(labels).numpy()                 # (10000,)
    preds = torch.cat(preds).numpy()                   # (10000,)
    print(f"特征矩阵: {feats.shape}   标签: {labels.shape}，共 {len(np.unique(labels))} 类")
    if is_cifar10:
        # 检查：应该得到和上次完全一样的预测，测试准确率应为 94.56%（224）/ 79.54%（32）
        print(f"检查 1：特征送回原来的 fc，测试准确率 {(preds == labels).mean():.2%}（应和报告一致）")
    else:
        print("检查 1：CIFAR-100 的类别 fc 根本没有输出，没有准确率可算；只保存它判成了 CIFAR-10 的哪一类")
    norms = np.linalg.norm(feats, axis=1)
    print(f"检查 2：归一化后向量长度在 {norms.min():.4f} ~ {norms.max():.4f} 之间（应都是 1）")

    FEAT_DIR.mkdir(exist_ok=True)
    prefix = "test" if is_cifar10 else "cifar100"
    np.save(FEAT_DIR / f"feats_{prefix}_{img_size}.npy", feats)
    np.save(FEAT_DIR / f"labels_{prefix}_{img_size}.npy", labels)
    if not is_cifar10:
        np.save(FEAT_DIR / f"preds_{prefix}_{img_size}.npy", preds)

    # 检查 3：同类的两张图应该比不同类的更像。随机取 2000 张，两两算余弦相似度
    # 归一化后余弦相似度就是点积，所以整个相似度矩阵只要一次矩阵乘法
    rng = np.random.default_rng(0)
    idx = rng.choice(len(labels), 2000, replace=False)
    f, y = feats[idx], labels[idx]
    S = f @ f.T                                        # (2000, 2000)，S[i, j] = 第 i 张和第 j 张的相似度
    iu = np.triu_indices(len(y), k=1)                  # 只取上三角：不和自己比，每一对只算一次
    same = (y[:, None] == y[None, :])[iu]              # 这一对是不是同一类
    scores = S[iu]
    print(f"检查 3：同类配对 {same.sum()} 对，平均相似度 {scores[same].mean():.3f}；"
          f"不同类配对 {(~same).sum()} 对，平均相似度 {scores[~same].mean():.3f}")
    if is_cifar10:
        for k, name in enumerate(classes):             # 每一类内部的平均相似度：越高说明这一类越"聚拢"
            m = same & (y[iu[0]] == k)
            print(f"  {name:5s} 类内平均相似度 {scores[m].mean():.3f}")
    print(f"已保存到 {FEAT_DIR}")


if __name__ == "__main__":
    main()
