"""第 2 步：在显卡上训练神经网络，并画出 loss 曲线。"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import build_model

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]

HERE = Path(__file__).parent
CKPT_DIR = HERE / "checkpoints"  # 模型权重存这里
FIG_DIR = HERE / "figures"       # 图片存这里
CKPT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"  # 有显卡就用显卡
print("使用设备:", device)

# ① 准备数据
# ToTensor 做了两件事：把图片变成张量，并且把像素值从 0～255 缩放到 0～1（每个值都除以 255）
transform = transforms.ToTensor()
train_set = datasets.MNIST(root=HERE / "data", train=True, download=True, transform=transform)
# DataLoader 每次取 64 张图片作为一批（batch），每一轮开始前都会打乱顺序
train_loader = DataLoader(train_set, batch_size=64, shuffle=True)

# ② 搭模型，然后把它放到显卡上
model = build_model().to(device)
print("模型参数（旋钮）总数:", sum(p.numel() for p in model.parameters()))

# ③ 选 loss 和优化器
loss_fn = nn.CrossEntropyLoss()  # 分类问题常用的 loss：正确答案的分数越低，loss 越大
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # Adam：会自动调整步子大小的优化器

# ④ 训练循环
EPOCHS = 5  # 把 6 万张图片完整学 5 遍，每一遍叫一个 epoch
loss_history = []
start = time.time()
for epoch in range(EPOCHS):
    total_loss, correct = 0.0, 0
    for images, labels in train_loader:  # 每次拿出一批：64 张图片和 64 个答案
        images, labels = images.to(device), labels.to(device)  # 搬到显卡上

        outputs = model(images)  # 猜：每张图片得到 10 个分数
        loss = loss_fn(outputs, labels)  # 算误差
        optimizer.zero_grad()  # 清掉上一批算出的梯度
        loss.backward()  # 自动求梯度
        optimizer.step()  # 调整参数

        loss_history.append(loss.item())
        total_loss += loss.item() * len(images)
        correct += (outputs.argmax(dim=1) == labels).sum().item()  # argmax：取分数最高的那个数字

    print(
        f"第 {epoch + 1} 轮  平均 loss = {total_loss / len(train_set):.4f}"
        f"  训练集准确率 = {correct / len(train_set):.2%}"
        f"  已用时 {time.time() - start:.0f} 秒"
    )

# ⑤ 保存训练好的参数，第 3 步要用
torch.save(model.state_dict(), CKPT_DIR / "mnist_model.pth")
print("模型已保存到 mnist_model.pth")

# ⑥ 画 loss 曲线：横轴是第几批，纵轴是这一批的 loss
plt.figure(figsize=(8, 4))
plt.plot(loss_history, linewidth=0.5)
plt.xlabel("第几批（batch）")
plt.ylabel("loss")
plt.title("训练过程中的 loss")
plt.tight_layout()
plt.savefig(FIG_DIR / "loss_curve.png", dpi=100)
print("loss 曲线已保存到 loss_curve.png")
plt.show()
