"""ResNet-18 微调：在 cifar10_tutorial.py 的基础上修改

和教程相比，主要改了三处（搜索“【改动”就能找到）：
  【改动 A】模型：教程的小网络 Net 换成在 ImageNet 上预训练过的 ResNet-18，最后一层改成 10 类
  【改动 B】数据划分：5 万张训练集切成 45000 张训练 + 5000 张验证，测试集 1 万张只在最后用一次
  【改动 C】记录：每个 epoch 记录 train loss、train acc、val loss、val acc，存进 CSV
另外配合这三处，还有几处新增（搜索“【新增”）：
  - 预处理：放大到 224×224，用 ImageNet 的均值和标准差归一化（预训练时就是这么处理的）
  - 训练前 model.train()，验证和测试前 model.eval()（ResNet 里有 BatchNorm，必须切换）
  - 验证准确率创新高时保存权重；训练结束后加载最好的权重，在测试集上只测一次

对比实验：把下面的 IMG_SIZE 改成 32，就是不放大图片、直接用 32×32 训练。
两次实验的输出文件名带尺寸后缀（如 history_224.csv、history_32.csv），互不覆盖。
"""
import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torchvision import models                 # 【新增】现成的模型，ResNet-18 在这里
from torchvision.transforms import v2

HERE = Path(__file__).parent           # 本文件所在的文件夹 ...\forpython\02_cifar10_resnet18_finetune\resnet18
DATA_DIR = HERE.parent / "data"        # 数据集在上一级的 02_cifar10_resnet18_finetune\data，和教程基线共用
CKPT_DIR = HERE / "checkpoints"        # 模型权重 best_{尺寸}.pth
RESULTS_DIR = HERE / "results"         # 每个 epoch 的记录 history_{尺寸}.csv、测试结果 test_result_{尺寸}.txt
FIG_DIR = HERE / "figures"             # 图片（混淆矩阵；训练曲线由 plot_curves.py 画）

IMG_SIZE = 224    # 输入图片的边长：224 = 放大到预训练时的尺寸（正式实验）；32 = 不放大（对比实验）
LR = 0.001        # 学习率（和教程一样）
EPOCHS = 10       # 训练轮数（教程是 2）
batch_size = 64   # 每批 64 张（教程是 4）。显存不够就减半
VAL_SIZE = 5000   # 【改动 B】从训练集里切出多少张做验证集
SEED = 42         # 随机种子：固定它，每次切出的验证集、初始的随机参数都一样，结果可以复现
NUM_WORKERS = 4   # 准备数据的帮手进程数。放大到 224 之后处理变慢，4 个比教程的 2 个更合适

classes = ('plane', 'car', 'bird', 'cat',
           'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

# 【新增】ImageNet 数据集 RGB 三个通道的均值和标准差。预训练时图片就是用这组数归一化的
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def evaluate(model, loader, criterion, device):
    """【新增】在验证集或测试集上算平均 loss 和准确率。只做前向，不更新参数。
    返回：平均 loss、准确率、所有正确答案、所有预测（后两个用来算混淆矩阵）"""
    model.eval()                         # 切换到评估模式：BatchNorm 改用训练时统计好的均值和方差
    total_loss, correct, total = 0.0, 0, 0
    all_labels, all_preds = [], []
    with torch.no_grad():                # 不需要求梯度：更快、更省显存
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item() * labels.size(0)  # loss 是一批的平均，乘回张数再累加
            predicted = outputs.argmax(1)            # 等价于教程里的 torch.max(outputs, 1) 取位置
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            all_labels.append(labels.cpu())
            all_preds.append(predicted.cpu())
    return total_loss / total, correct / total, torch.cat(all_labels), torch.cat(all_preds)


def main():
    for d in (CKPT_DIR, RESULTS_DIR, FIG_DIR):
        d.mkdir(exist_ok=True)           # 输出文件夹不存在就新建
    torch.manual_seed(SEED)              # 【新增】固定随机种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device, "  输入尺寸:", IMG_SIZE)

    # ===================== 预处理 =====================
    # 【新增】和预训练时保持一致：放大到 224×224，用 ImageNet 的均值和标准差归一化
    steps = [v2.ToImage()]
    if IMG_SIZE != 32:
        steps.append(v2.Resize(IMG_SIZE))     # 32×32 → 224×224（对比实验时不放大）
    steps += [v2.ToDtype(torch.float32, scale=True),
              v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    transform = v2.Compose(steps)

    # ===================== 第 1 块：数据 =====================
    # 【改动 B】原来的 5 万张训练集，随机切成训练集和验证集
    full_trainset = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True,
                                                 download=True, transform=transform)
    n_train = len(full_trainset) - VAL_SIZE   # 50000 - 5000 = 45000
    trainset, valset = torch.utils.data.random_split(
        full_trainset, [n_train, VAL_SIZE],
        generator=torch.Generator().manual_seed(SEED))  # 固定种子：每次切出来的都是同样的 5000 张
    testset = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False,
                                           download=True, transform=transform)

    # persistent_workers=True：帮手进程在 epoch 之间不关闭，省去每轮重新启动的几秒钟
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True,
                                              num_workers=NUM_WORKERS, persistent_workers=True)
    valloader = torch.utils.data.DataLoader(valset, batch_size=batch_size, shuffle=False,
                                            num_workers=NUM_WORKERS, persistent_workers=True)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False,
                                             num_workers=NUM_WORKERS)
    print(f"训练集 {len(trainset)} 张，验证集 {len(valset)} 张，测试集 {len(testset)} 张")

    images, labels = next(iter(trainloader))
    print("一批图片的 shape:", images.shape)  # 正式实验应为 [64, 3, 224, 224]
    print("一批标签的 shape:", labels.shape)  # [64]

    # ===================== 第 2 块：模型 =====================
    # 【改动 A】加载在 ImageNet 上预训练好的 ResNet-18（第一次运行会自动下载约 45 MB 的权重）
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    # 原来的最后一层是 512 → 1000（ImageNet 有 1000 类），换成 512 → 10。只有这一层是随机初始化的
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)
    print("模型参数总数:", sum(p.numel() for p in model.parameters()))

    # ===================== 第 3 块：loss 和优化器（和教程一样） =====================
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9)

    # ===================== 第 4 块：训练循环 =====================
    history = []                                   # 【改动 C】每个 epoch 一行记录
    csv_path = RESULTS_DIR / f"history_{IMG_SIZE}.csv"
    best_path = CKPT_DIR / f"best_{IMG_SIZE}.pth"
    best_val_acc, best_epoch = 0.0, 0
    start = time.time()

    for epoch in range(EPOCHS):
        model.train()                              # 【新增】切换到训练模式（evaluate 里切成了 eval，每轮都要切回来）
        running_loss, correct, total = 0.0, 0, 0
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)

            optimizer.zero_grad()              # 核心五行，和教程完全一样
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # 【改动 C】累加整个 epoch 的 loss 和答对数，用来算 train loss 和 train acc
            running_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
            if i % 200 == 199:                 # 一个 epoch 要一两分钟，中途打印一下进度
                print(f'  [{epoch + 1}, {i + 1:4d}/{len(trainloader)}] loss: {running_loss / total:.3f}')

        # 【改动 C】一个 epoch 结束：算出 4 个数
        train_loss, train_acc = running_loss / total, correct / total
        val_loss, val_acc, _, _ = evaluate(model, valloader, criterion, device)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc})
        print(f'epoch {epoch + 1:2d}/{EPOCHS}  train loss {train_loss:.4f}  train acc {train_acc:.2%}  '
              f'val loss {val_loss:.4f}  val acc {val_acc:.2%}  已用时 {time.time() - start:.0f} 秒')

        # 每个 epoch 都重写一次 CSV：中途停掉也不会丢失已经跑完的记录
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)

        # 【新增】验证准确率创新高时保存权重
        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch + 1
            torch.save(model.state_dict(), best_path)
            print(f'  ↑ 验证准确率创新高，已保存到 {best_path.name}')

    print(f'Finished Training，共用时 {time.time() - start:.0f} 秒。'
          f'最好的是第 {best_epoch} 个 epoch，验证准确率 {best_val_acc:.2%}')

    # ===================== 测试：只在最后用一次 =====================
    # 【新增】加载验证集上最好的那份权重，在测试集上测一次，这个数就是报告里的最终结果
    model.load_state_dict(torch.load(best_path, weights_only=True))
    test_loss, test_acc, y_true, y_pred = evaluate(model, testloader, criterion, device)
    print(f'\n测试集准确率（最终结果）: {test_acc:.2%}   测试集 loss: {test_loss:.4f}')

    lines = [f"输入尺寸: {IMG_SIZE}",
             f"最好的 epoch: {best_epoch}（验证准确率 {best_val_acc:.2%}）",
             f"测试集准确率: {test_acc:.2%}",
             f"测试集 loss: {test_loss:.4f}",
             "每个类别的准确率:"]
    cm = confusion_matrix(y_true, y_pred, labels=range(10))
    for k, name in enumerate(classes):
        acc_k = cm[k, k] / cm[k].sum()
        lines.append(f"  {name:5s} {acc_k:.1%}")
        print(f'Accuracy for class: {name:5s} is {acc_k:.1%}')
    (RESULTS_DIR / f"test_result_{IMG_SIZE}.txt").write_text("\n".join(lines), encoding="utf-8")

    ConfusionMatrixDisplay(cm, display_labels=classes).plot(cmap="Blues", colorbar=False, xticks_rotation=45)
    plt.title(f"ResNet-18 ({IMG_SIZE}x{IMG_SIZE}) test acc {test_acc:.2%}")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"confusion_matrix_{IMG_SIZE}.png", dpi=100)
    print(f'结果已保存：{csv_path.name}、{best_path.name}、test_result_{IMG_SIZE}.txt、confusion_matrix_{IMG_SIZE}.png')
    plt.show()


if __name__ == "__main__":
    main()
