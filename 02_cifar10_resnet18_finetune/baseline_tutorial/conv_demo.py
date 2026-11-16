"""卷积演示：
  第 1 部分：手算一次 3×3 卷积，再和 PyTorch 算的结果对比
  第 2 部分：用人设计的“边缘检测”卷积核处理真实的 CIFAR-10 图片，看卷积能提取出什么
  第 3 部分：一批图片流过教程里的 Net 时，每一层的形状和参数个数
  第 4 部分：训练好的 Net 第一层学到的卷积核长什么样（需要先运行 cifar10_tutorial.py）
"""
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torchvision
from torchvision.transforms import v2

from cifar10_tutorial import CKPT_DIR, DATA_DIR, FIG_DIR, Net, classes

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

# ============ 第 1 部分：手算一次卷积 ============
print("=" * 20, "第 1 部分：手算卷积", "=" * 20)
image = torch.tensor([[1, 2, 0, 1, 3],
                      [1, 4, 3, 0, 2],
                      [2, 2, 1, 1, 0],
                      [0, 1, 3, 2, 1],
                      [1, 0, 2, 4, 1]], dtype=torch.float32)
kernel = torch.tensor([[0, 1, 0],
                       [1, 0, 1],
                       [0, 1, 0]], dtype=torch.float32)
print("输入（5×5）：\n", image.int())
print("卷积核（3×3）：\n", kernel.int())

out_size = 5 - 3 + 1  # 3×3 的核在 5×5 的图上，每个方向能放 3 个位置
manual = torch.zeros(out_size, out_size)
for r in range(out_size):
    for c in range(out_size):
        patch = image[r:r + 3, c:c + 3]  # 卷积核当前盖住的 3×3 区域
        products = (patch * kernel).flatten()  # 对应位置相乘，得到 9 个数
        manual[r, c] = products.sum()  # 9 个数加起来，就是输出的一个值
        terms = "+".join(str(int(v)) for v in products)
        print(f"位置({r},{c})：{terms} = {int(manual[r, c])}")

# PyTorch 要求形状是 [批大小, 通道, 高, 宽]，所以前面补两个维度
torch_out = F.conv2d(image[None, None], kernel[None, None])[0, 0]
print("手算结果：\n", manual.int())
print("PyTorch 结果：\n", torch_out.int())
print("两者一致：", torch.equal(manual, torch_out))

# ============ 第 2 部分：边缘检测 ============
print("\n" + "=" * 20, "第 2 部分：边缘检测", "=" * 20)
testset = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False, download=True,
                                       transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]))
vertical = torch.tensor([[-1, 0, 1],
                         [-2, 0, 2],
                         [-1, 0, 1]], dtype=torch.float32)  # 左暗右亮（或相反）的地方输出大：竖直边缘
horizontal = vertical.T  # 上暗下亮（或相反）的地方输出大：水平边缘
print("竖直边缘核：\n", vertical.int())

idx = [0, 1, 3, 6]  # 测试集里的几张图
fig, axes = plt.subplots(len(idx), 4, figsize=(8, 2.2 * len(idx)))
for row, i in enumerate(idx):
    img, label = testset[i]  # img: [3, 32, 32]，值在 0～1
    gray = img.mean(dim=0)  # 三个通道取平均，变成灰度图 [32, 32]
    v = F.conv2d(gray[None, None], vertical[None, None], padding=1)[0, 0].abs()
    h = F.conv2d(gray[None, None], horizontal[None, None], padding=1)[0, 0].abs()
    for ax, pic, title in zip(axes[row], [img.permute(1, 2, 0), gray, v, h],
                              [f"原图：{classes[label]}", "灰度", "竖直边缘", "水平边缘"]):
        ax.imshow(pic, cmap=None if pic.dim() == 3 else "gray")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
plt.tight_layout()
plt.savefig(FIG_DIR / "conv_edges.png", dpi=110)
print("边缘检测结果已保存到 conv_edges.png")

# ============ 第 3 部分：形状变化 ============
print("\n" + "=" * 20, "第 3 部分：数据流过 Net 时的形状", "=" * 20)
net = Net()
x = torch.zeros(4, 3, 32, 32)
print(f"{'输入':24} {str(tuple(x.shape)):18}")
steps = [("conv1（6 个 5×5×3 的核）", net.conv1), ("ReLU", F.relu), ("池化 2×2", net.pool),
         ("conv2（16 个 5×5×6 的核）", net.conv2), ("ReLU", F.relu), ("池化 2×2", net.pool),
         ("拉平", lambda t: torch.flatten(t, 1)),
         ("fc1", net.fc1), ("ReLU", F.relu), ("fc2", net.fc2), ("ReLU", F.relu), ("fc3", net.fc3)]
for name, layer in steps:
    x = layer(x)
    n = sum(p.numel() for p in layer.parameters()) if isinstance(layer, torch.nn.Module) else 0
    print(f"{name:24} {str(tuple(x.shape)):18} 参数 {n}")
print("参数总数:", sum(p.numel() for p in net.parameters()))

# ============ 第 4 部分：训练学到的卷积核 ============
model_path = CKPT_DIR / "cifar_net.pt"
if model_path.exists():
    net.load_state_dict(torch.load(model_path, weights_only=True))
    w = net.conv1.weight.detach()  # [6, 3, 5, 5]：6 个核，每个核 3 个通道、5×5
    print("\n第一层卷积核的形状:", tuple(w.shape))
    fig, axes = plt.subplots(1, 6, figsize=(9, 1.9))
    for k, ax in enumerate(axes):
        kk = w[k].permute(1, 2, 0)  # 变成 [5, 5, 3]，当成一张 5×5 的小彩色图来看
        kk = (kk - kk.min()) / (kk.max() - kk.min())  # 拉伸到 0～1 方便显示
        ax.imshow(kk)
        ax.set_title(f"核 {k}", fontsize=9)
        ax.axis("off")
    plt.suptitle("conv1 训练后学到的 6 个卷积核（5×5×3，按彩色图显示）", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "learned_kernels.png", dpi=110)
    print("学到的卷积核已保存到 learned_kernels.png")
else:
    print("\n还没有训练好的模型，先运行 cifar10_tutorial.py 再看第 4 部分")

plt.show()
