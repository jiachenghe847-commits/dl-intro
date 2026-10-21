"""第 3 步：用模型从没见过的 1 万张测试图片考它，算准确率和混淆矩阵，再看看它错在哪里。"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from torchvision import datasets, transforms

from model import build_model

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]

HERE = Path(__file__).parent
CKPT_DIR = HERE / "checkpoints"  # 读：第 2 步保存的模型权重
FIG_DIR = HERE / "figures"       # 写：图片
FIG_DIR.mkdir(exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

# 读入测试集（训练时模型从没见过这些图片）
test_set = datasets.MNIST(root=HERE / "data", train=False, download=True, transform=transforms.ToTensor())

# 搭一个同样结构的网络，把第 2 步训练好的参数装进去
model = build_model().to(device)
model.load_state_dict(torch.load(CKPT_DIR / "mnist_model.pth", map_location=device))
model.eval()  # 切换到“考试模式”

# 让模型对 1 万张图片逐一作答
images = torch.stack([img for img, _ in test_set]).to(device)  # 形状 (10000, 1, 28, 28)
true = test_set.targets.numpy()  # 正确答案
with torch.no_grad():  # 考试时不需要求梯度，关掉可以省显存、更快
    pred = model(images).argmax(dim=1).cpu().numpy()  # 模型的回答

# ---- 准确率 ----
acc = accuracy_score(true, pred)
print(f"测试集准确率: {acc:.2%}（{(true == pred).sum()} / {len(true)} 张答对）")

# ---- 混淆矩阵 ----
cm = confusion_matrix(true, pred)
print("\n混淆矩阵（行 = 真实数字，列 = 模型的回答）：")
print(cm)

# 找出最容易搞混的一对：把对角线（答对的）清零，剩下最大的那个格子
off = cm.copy()
np.fill_diagonal(off, 0)
r, c = np.unravel_index(off.argmax(), off.shape)
print(f"\n最常见的错误：把 {r} 认成 {c}，共 {off[r, c]} 次")

# 每个数字各自的正确率
print("\n每个数字的正确率：")
for d in range(10):
    print(f"  {d}: {cm[d, d] / cm[d].sum():.2%}")

ConfusionMatrixDisplay(cm).plot(cmap="Blues", colorbar=False)
plt.xlabel("模型的回答")
plt.ylabel("真实数字")
plt.title(f"混淆矩阵（准确率 {acc:.2%}）")
plt.tight_layout()
plt.savefig(FIG_DIR / "confusion_matrix.png", dpi=100)

# ---- 看看认错的图片长什么样 ----
wrong = np.where(true != pred)[0]
fig, axes = plt.subplots(2, 8, figsize=(12, 3.8))
for ax, i in zip(axes.flat, wrong[:16]):
    ax.imshow(test_set[i][0].squeeze(), cmap="gray")
    ax.set_title(f"真实 {true[i]} / 猜 {pred[i]}", color="red")
    ax.axis("off")
plt.suptitle("模型认错的图片")
plt.tight_layout()
plt.savefig(FIG_DIR / "mistakes.png", dpi=100)
print("\n混淆矩阵图已保存到 confusion_matrix.png，认错的图片已保存到 mistakes.png")
plt.show()
