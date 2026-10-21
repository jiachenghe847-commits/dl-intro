"""学习率实验：用教程的网络和设置（batch 4、SGD momentum 0.9、训练 2 轮），
只改学习率，比较 loss 下降速度和最终测试准确率。
整个实验要训练 4 次，在 RTX 5060 上大约需要十几分钟。
"""
import math
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision.transforms import v2

from cifar10_tutorial import DATA_DIR, EPOCHS, FIG_DIR, RESULTS_DIR, Net, batch_size

LRS = [0.0001, 0.001, 0.01, 0.1]  # 0.001 是教程的默认值


def train_and_test(lr, trainloader, testloader, device):
    torch.manual_seed(0)  # 每次用同样的初始参数，保证只有学习率不同
    net = Net().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=lr, momentum=0.9)

    loss_log = []
    for epoch in range(EPOCHS):
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            if i % 2000 == 1999:
                loss_log.append(running_loss / 2000)
                print(f"  lr={lr} [{epoch + 1}, {i + 1:5d}] loss: {running_loss / 2000:.3f}")
                running_loss = 0.0

    correct = total = 0
    with torch.no_grad():
        for data in testloader:
            images, labels = data[0].to(device), data[1].to(device)
            predicted = net(images).argmax(1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return loss_log, 100 * correct / total


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    trainset = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True, download=True, transform=transform)
    testset = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)

    results = {}
    for lr in LRS:
        start = time.time()
        print(f"开始训练 lr={lr}")
        loss_log, acc = train_and_test(lr, trainloader, testloader, device)
        results[lr] = (loss_log, acc)
        print(f"lr={lr}  测试准确率 {acc:.2f}%  用时 {time.time() - start:.0f} 秒\n")

    # 汇总表
    lines = ["学习率    最后的 loss    测试准确率"]
    for lr, (loss_log, acc) in results.items():
        last = loss_log[-1]
        last_str = f"{last:.3f}" if math.isfinite(last) else "nan（发散）"
        lines.append(f"{lr:<9} {last_str:<14} {acc:.2f}%")
    summary = "\n".join(lines)
    print(summary)
    (RESULTS_DIR / "lr_results.txt").write_text(summary, encoding="utf-8")

    # 画在一张图上对比
    plt.figure(figsize=(8, 4.5))
    for lr, (loss_log, acc) in results.items():
        xs = range(2000, 2000 * len(loss_log) + 1, 2000)
        plt.plot(xs, loss_log, marker="o", label=f"lr={lr}（测试 {acc:.1f}%）")
    plt.xlabel("mini-batches")
    plt.ylabel("loss（每 2000 批的平均）")
    plt.title("不同学习率下的 loss 曲线")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "lr_comparison.png", dpi=100)
    print("对比图已保存到 lr_comparison.png，汇总表已保存到 lr_results.txt")
    plt.show()


if __name__ == "__main__":
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    main()
