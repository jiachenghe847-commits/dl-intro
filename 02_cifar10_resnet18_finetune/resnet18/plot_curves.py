"""第 6 天：根据 resnet18_finetune.py 保存的 history_{尺寸}.csv 画训练曲线

每个尺寸画两张图（横轴都是 epoch）：
  loss_curve_{尺寸}.png      train loss 和 val loss 画在同一张图上
  accuracy_curve_{尺寸}.png  train accuracy 和 val accuracy 画在同一张图上
图上的文字用英文，可以直接放进英文报告。
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"   # 读：resnet18_finetune.py 保存的 history_{尺寸}.csv
FIG_DIR = HERE / "figures"       # 写：画好的曲线图
SIZES = [224, 32]   # 要画哪几组实验：224 是正式实验，32 是对比实验


def read_history(path):
    """读 CSV，返回一个字典：每一列是一个列表，比如 h["val_acc"] = [0.9212, 0.9412, ...]"""
    h = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):     # 每一行读成一个字典：{'epoch': '1', 'train_loss': '0.505...', ...}
            h["epoch"].append(int(row["epoch"]))           # CSV 里读出来的都是文字，要转成数字
            for key in ["train_loss", "train_acc", "val_loss", "val_acc"]:
                h[key].append(float(row[key]))
    return h


def plot_curves(size):
    h = read_history(RESULTS_DIR / f"history_{size}.csv")
    epochs = h["epoch"]

    # 最好的 epoch：验证准确率最高的那一轮（也就是 best_{尺寸}.pth 保存的那一轮）
    best_i = h["val_acc"].index(max(h["val_acc"]))
    best_epoch = epochs[best_i]
    # val loss 最低的那一轮：val loss 从这里开始掉头上升，是过拟合开始的信号
    min_loss_i = h["val_loss"].index(min(h["val_loss"]))

    # ---------- 图 1：loss 曲线 ----------
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(epochs, h["train_loss"], marker="o", label="train loss")
    ax.plot(epochs, h["val_loss"], marker="o", label="val loss")
    ax.scatter(epochs[min_loss_i], h["val_loss"][min_loss_i], s=200, facecolors="none",
               edgecolors="red", linewidths=1.5, zorder=3,
               label=f"lowest val loss (epoch {epochs[min_loss_i]})")   # 圈出 val loss 最低点
    ax.axvline(best_epoch, linestyle="--", color="gray", label=f"best val acc (epoch {best_epoch})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(f"ResNet-18 fine-tuning on CIFAR-10 ({size}x{size}): loss")
    ax.set_xticks(epochs)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"loss_curve_{size}.png", dpi=150)

    # ---------- 图 2：accuracy 曲线 ----------
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(epochs, [a * 100 for a in h["train_acc"]], marker="o", label="train accuracy")  # 换算成百分比
    ax.plot(epochs, [a * 100 for a in h["val_acc"]], marker="o", label="val accuracy")
    ax.axvline(best_epoch, linestyle="--", color="gray", label=f"best val acc (epoch {best_epoch})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy (%)")
    ax.set_title(f"ResNet-18 fine-tuning on CIFAR-10 ({size}x{size}): accuracy")
    ax.set_xticks(epochs)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"accuracy_curve_{size}.png", dpi=150)

    print(f"{size}x{size}: best val acc {h['val_acc'][best_i]:.2%} at epoch {best_epoch}; "
          f"lowest val loss {h['val_loss'][min_loss_i]:.4f} at epoch {epochs[min_loss_i]}; "
          f"final train-val acc gap {(h['train_acc'][-1] - h['val_acc'][-1]) * 100:.1f} points")
    print(f"  saved loss_curve_{size}.png and accuracy_curve_{size}.png")


if __name__ == "__main__":
    FIG_DIR.mkdir(exist_ok=True)
    for size in SIZES:
        plot_curves(size)
    plt.show()
