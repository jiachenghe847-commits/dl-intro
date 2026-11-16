"""第 1 步：下载 MNIST 数据集，看看数据长什么样。"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from torchvision import datasets

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 让图里能显示中文

HERE = Path(__file__).parent  # 本脚本所在的文件夹
DATA_DIR = HERE / "data"
FIG_DIR = HERE / "figures"    # 图片存这里
FIG_DIR.mkdir(exist_ok=True)

# 下载数据集。第一次运行会从网上下载（约 50 MB）到 data 文件夹，以后直接读取本地文件
train_set = datasets.MNIST(root=DATA_DIR, train=True, download=True)
test_set = datasets.MNIST(root=DATA_DIR, train=False, download=True)

print("训练集图片数量:", len(train_set))  # 用来训练模型
print("测试集图片数量:", len(test_set))  # 训练时不给模型看，最后用来考它

# ---- 看第 1 张图片 ----
img, label = train_set[0]  # 每条数据 = 一张图片 + 它的正确答案（叫“标签”）
arr = np.array(img)  # 把图片转成 numpy 数组，就能看到里面的数字了
print("\n第 1 张图片的标签（正确答案）:", label)
print("数组形状:", arr.shape, "  像素最小值:", arr.min(), "  最大值:", arr.max())

# 用字符把这张图“画”在终端里：越亮的像素用越“重”的字符
print("\n用字符画出来：")
for row in arr:
    print("".join("#" if v > 170 else "+" if v > 85 else "." if v > 0 else " " for v in row))

# 看看真实的数字：第 7～11 行、第 10～17 列（正好是笔画边缘的一小块）
print("\n其中一小块的原始像素值（0 = 黑底，255 = 最亮的笔画）：")
print(arr[7:12, 10:18])

# ---- 每个数字各有多少张？----
counts = np.bincount(train_set.targets.numpy())
print("\n训练集里每个数字的数量：")
for digit, n in enumerate(counts):
    print(f"  {digit}: {n} 张")

# ---- 画出前 16 张图片 ----
fig, axes = plt.subplots(2, 8, figsize=(12, 3.5))
for i, ax in enumerate(axes.flat):
    img, label = train_set[i]
    ax.imshow(img, cmap="gray")
    ax.set_title(f"标签: {label}")
    ax.axis("off")
plt.tight_layout()
plt.savefig(FIG_DIR / "samples.png", dpi=100)
print("\n前 16 张图片已保存到 samples.png")
plt.show()
