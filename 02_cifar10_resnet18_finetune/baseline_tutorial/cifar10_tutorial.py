"""CIFAR-10 基线：PyTorch 官方教程 Training a Classifier

教程原文：https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html
网络结构、超参数（batch 4、SGD lr=0.001 momentum=0.9、训练 2 轮）和原教程保持一致。

按作业要求改了三处，搜索“【改动”就能找到：
  【改动 1】把模型和数据搬到 GPU
  【改动 2】打印一批数据的 shape
  【改动 3】学习率提出来做成变量 LR，方便修改
另外还有两处为了在 Windows 上运行和方便写报告做的调整：
  - 主体代码放进 main() 函数，最后用 if __name__ == "__main__" 调用。
    原因：DataLoader 的 num_workers=2 会启动子进程，Windows 上不这么写会报错。
  - 额外保存了 loss 曲线图，测试准确率多打印两位小数。
"""
import time                          # Python 自带的时间工具：记下开始时刻，之后相减得到训练用了多少秒
from pathlib import Path             # Python 自带的路径工具：用来拼接、处理文件和文件夹的地址（不是数据集）

import matplotlib.pyplot as plt      # 画图库：这个文件里用来显示图片和画 loss 曲线
import numpy as np                   # 数组计算的基础库：这里只在 imshow 里用来调换维度顺序
import torch                         # PyTorch 本体：张量、GPU 计算、自动求导（loss.backward() 就靠它）
import torch.nn as nn                # 神经网络“零件库”：各种层（Conv2d、Linear、MaxPool2d）、loss（CrossEntropyLoss）、
                                     #   模型的父类 nn.Module。CNN、全连接网络都是用它拼出来的
import torch.nn.functional as F      # 没有参数的计算函数：这里只用了 F.relu（负数变 0）。
                                     #   有参数的层用 nn，没参数的计算用 F
import torch.optim as optim          # 优化器：拿到梯度后，按规则更新参数（optimizer.step()）。
                                     #   注意：梯度是 loss.backward() 算的，不是优化器算的
import torchvision                   # PyTorch 的图像配套库：现成的数据集（CIFAR10）、图片处理工具、
                                     #   现成的模型（之后要用的 ResNet-18 就在这里）
from torchvision.transforms import v2  # 图片预处理工具（第 2 版）：转成张量、缩放、归一化，以后还能做数据增强

HERE = Path(__file__).parent         # 本代码文件所在的文件夹，即 ...\forpython\02_cifar10_resnet18_finetune\baseline_tutorial
                                     #   （__file__ 是本文件的完整路径，.parent 取它的上一级）
DATA_DIR = HERE.parent / "data"      # 拼接路径（这里的 / 不是除法）：数据集存放在上一级的 ...\forpython\02_cifar10_resnet18_finetune\data
                                     #   （和 resnet18 文件夹共用同一份数据）
                                     #   用 HERE 来拼，不管从哪个目录运行程序，都能找到同一个位置
CKPT_DIR = HERE / "checkpoints"      # 训练好的模型权重存这里
FIG_DIR = HERE / "figures"           # 图片存这里
RESULTS_DIR = HERE / "results"       # 文本结果存这里
for _d in (CKPT_DIR, FIG_DIR, RESULTS_DIR):
    _d.mkdir(exist_ok=True)          # 文件夹不存在就新建（已经存在就跳过）

LR = 0.001        # 学习率：每处理一批数据、更新一次参数时，步子迈多大  【改动 3】
EPOCHS = 2        # 训练轮数：把全部 5 万张训练图片完整学 2 遍
batch_size = 4    # 每批 4 张：4 张图同时送进显卡，算一次 loss，更新一次参数
                  #   5 万张 ÷ 4 = 12,500 批 = 1 个 epoch；2 个 epoch 一共更新参数 25,000 次

classes = ('plane', 'car', 'bird', 'cat',
           'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
                  # 编号 → 名字的对照表（元组，内容不能改）。数据和模型用的都是数字 0～9，
                  #   classes[3] 就是 'cat'，只在打印时把数字翻译成名字。顺序必须和 CIFAR-10 官方编号一致


# ===================== 第 2 块：模型 =====================
# 继承 nn.Module 的类：__init__ 里准备零件（各个层），forward 里写数据怎么流过这些层
class Net(nn.Module):              # 继承 nn.Module（需要先 import torch.nn as nn）
    def __init__(self):
        super().__init__()         # 初始化父类：准备好“登记本”，后面的层才能被自动登记
        self.conv1 = nn.Conv2d(3, 6, 5)    # 6 个 5×5×3 的卷积核，每个核同时盖住 R、G、B 三层，输出 6 张特征图
        self.pool = nn.MaxPool2d(2, 2)     # 每 2×2 只保留最大值，长宽减半（像素数变 1/4），没有参数
        self.conv2 = nn.Conv2d(6, 16, 5)   # 16 个 5×5×6 的卷积核，组合上一层的 6 张特征图，输出 16 张
        self.fc1 = nn.Linear(16 * 5 * 5, 120)  # 120 个检测器，每个有 400 个权重
        self.fc2 = nn.Linear(120, 84)      # 84 个检测器，每个有 120 个权重
        self.fc3 = nn.Linear(84, 10)       # 10 个检测器，输出 10 个原始分数（不是概率）

    def forward(self, x):                  # x: [4, 3, 32, 32]  4 张图，每张 R、G、B 三层，每层 32×32
        x = self.pool(F.relu(self.conv1(x)))  # 卷积 [4,6,28,28] → ReLU → 池化 [4,6,14,14]：提取边缘、颜色等简单特征
        x = self.pool(F.relu(self.conv2(x)))  # 卷积 [4,16,10,10] → ReLU → 池化 [4,16,5,5]：组合成更大范围的复杂特征 （每次卷积过后 特征会越来明显）
        x = torch.flatten(x, 1)               # 每张图的 16×5×5 拉成 400 个数（batch 维不动）→ [4, 400]
        x = F.relu(self.fc1(x))               # → [4, 120]
        x = F.relu(self.fc2(x))               # → [4, 84]
        x = self.fc3(x)                       # → [4, 10]，原始分数；softmax 在交叉熵里做
        return x


def imshow(img):                   # 显示样本图片（不是画 loss 曲线）
    img = img / 2 + 0.5            # 反归一化：-1～1 变回 0～1，只为了正常显示
    npimg = img.numpy()            # 张量 → numpy 数组，matplotlib 只认 numpy
    plt.imshow(np.transpose(npimg, (1, 2, 0)))  # [通道,高,宽] → [高,宽,通道]，matplotlib 要求的顺序
    plt.show()                     # 弹出窗口，关掉后程序才继续
 
def main():                          # 定义主函数，文件最底下调用 main() 时才执行
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 有 NVIDIA 显卡就用 cuda，否则用 CPU  【改动 1】
    print("使用设备:", device)

    # 图片处理流水线：每张图依次经过下面三步（现在只是定义配方，取图时才执行）
    transform = v2.Compose([
        v2.ToImage(),                           # PIL 图片 → 张量 [3,32,32]，整数 0～255
        v2.ToDtype(torch.float32, scale=True),  # 转成小数，scale=True 表示同时除以 255 → 0～1
        v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])  # 每个通道 (x-0.5)/0.5 → -1～1，以 0 为中心

    # Dataset：“一副牌”，知道 5 万张训练图在哪里，能取出第 i 张图 + 标签（不会开始训练）
    trainset = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True,       # train=True：训练集
                                            download=True, transform=transform)  # 没有就下载；取图时用 transform 处理
    # DataLoader：“发牌员”，每次取 4 张打包成一批 [4,3,32,32]
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size,
                                              shuffle=True,     # 每轮开始前打乱顺序
                                              num_workers=2)    # 2 个帮手进程提前准备数据

    testset = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False,       # train=False：1 万张测试图
                                           download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size,
                                             shuffle=False, num_workers=2)  # 测试不打乱，顺序固定

    dataiter = iter(trainloader)             # 让发牌员准备开始发牌
    images, labels = next(dataiter)          # 发出一批：images [4,3,32,32]，labels [4]

    print("一批图片的 shape:", images.shape)  # torch.Size([4, 3, 32, 32])  【改动 2】
    print("一批标签的 shape:", labels.shape)  # torch.Size([4])  【改动 2】

    print(' '.join(f'{classes[labels[j]]:5s}' for j in range(batch_size)))  # 4 个标签翻译成名字，对齐打印
    imshow(torchvision.utils.make_grid(images))  # 4 张图拼成一张显示，检查数据和标签对不对得上

    net = Net().to(device)                   # 按图纸造出模型（参数随机），搬到显卡  【改动 1】
    print("模型参数总数:", sum(p.numel() for p in net.parameters()))  # 每个参数张量的元素个数加起来 = 62006

    # ===================== 第 3 块：loss 和优化器 =====================
    criterion = nn.CrossEntropyLoss()  # 交叉熵：10 个分数 → softmax 变概率 → -ln(正确答案的概率) → 一批取平均
    optimizer = optim.SGD(net.parameters(), lr=LR, momentum=0.9)
                                       # SGD 带动量：速度 = 0.9×旧速度 + 梯度，参数 -= 学习率×速度
                                       # net.parameters() 告诉优化器要更新哪些参数（全部 62006 个）
    # ===================== 第 4 块：训练循环 =====================
    loss_log = []                    # 记录每 2000 批的平均 loss，最后画曲线用
    start = time.time()                # 记下开始时刻
    for epoch in range(EPOCHS):        # 外层循环：整个训练集过 2 遍

        running_loss = 0.0             # 累加最近 2000 批的 loss（每打印一次清零）
        for i, data in enumerate(trainloader, 0):  # 内层循环：每次拿一批，i 是批的编号（从 0 开始）
            inputs, labels = data[0].to(device), data[1].to(device)  # 图片 [4,3,32,32]、标签 [4]，搬到显卡  【改动 1】

            optimizer.zero_grad()              # 清空梯度（梯度默认累加，不清就会混进上一批的）
            outputs = net(inputs)              # 前向：自动调用 forward，得到 [4,10] 的分数
            loss = criterion(outputs, labels)  # 算 loss：一个数，4 张图的平均
            loss.backward()                    # 反向：链式法则算出每个参数的梯度
            optimizer.step()                   # 按梯度和动量更新全部参数

            running_loss += loss.item()        # .item() 把张量变成普通数字，累加
            if i % 2000 == 1999:               # 每到第 2000、4000……批
                print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 2000:.3f}'
                      f'   已用时 {time.time() - start:.0f} 秒')  # 打印这 2000 批的平均 loss 和用时
                loss_log.append(running_loss / 2000)  # 记下来，最后画曲线
                running_loss = 0.0             # 清零，开始累加下一个 2000 批

    print('Finished Training')

    PATH = CKPT_DIR / 'cifar_net.pt'
    torch.save(net.state_dict(), PATH)  # 保存全部参数（不含网络结构），以后可以直接读取，不用重新训练

    # ===================== 测试 =====================
    dataiter = iter(testloader)
    images, labels = next(dataiter)
    print('GroundTruth: ', ' '.join(f'{classes[labels[j]]:5s}' for j in range(4)))

    # 重新读入保存的模型（原教程这样做，是为了演示怎么保存和读取）
    net = Net().to(device)  # 【改动 1】
    net.load_state_dict(torch.load(PATH, weights_only=True))

    outputs = net(images.to(device))  # 【改动 1】
    _, predicted = torch.max(outputs, 1)  # 取 10 个分数里最高的那个
    print('Predicted:   ', ' '.join(f'{classes[predicted[j]]:5s}' for j in range(4)))

    # 在全部 1 万张测试图片上算准确率
    correct = 0
    total = 0
    correct_pred = {classname: 0 for classname in classes}
    total_pred = {classname: 0 for classname in classes}
    with torch.no_grad():  # 测试时不需要算梯度
        for data in testloader:
            images, labels = data[0].to(device), data[1].to(device)  # 【改动 1】
            outputs = net(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            # 按类别统计
            for label, prediction in zip(labels, predicted):
                if label == prediction:
                    correct_pred[classes[label]] += 1
                total_pred[classes[label]] += 1

    print(f'Accuracy of the network on the 10000 test images: {100 * correct / total:.2f} %')
    for classname, correct_count in correct_pred.items():
        accuracy = 100 * float(correct_count) / total_pred[classname]
        print(f'Accuracy for class: {classname:5s} is {accuracy:.1f} %')

    # 画 loss 曲线
    plt.figure(figsize=(7, 4))
    plt.plot(range(2000, 2000 * len(loss_log) + 1, 2000), loss_log, marker="o")
    plt.xlabel("mini-batches")
    plt.ylabel("loss (avg of 2000 batches)")
    plt.title(f"CIFAR-10 tutorial Net, lr={LR}, test acc {100 * correct / total:.2f}%")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "loss_curve.png", dpi=100)
    plt.show()


if __name__ == "__main__":
    main()
