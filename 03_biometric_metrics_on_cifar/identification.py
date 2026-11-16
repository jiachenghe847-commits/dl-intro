"""第 3 天：Identification（1:N）实验，算 rank-k 识别率，画 CMC 曲线

把 CIFAR-10 的 10 个类别当成 10 个"人"：每类随机取几张图注册（求平均做模板，组成 gallery），
其余的图都当 probe，看每个 probe 的正确身份在排序里排第几。

Usage (from the repository root, 先运行 extract_features.py 生成特征):
    python 03_biometric_metrics_on_cifar/identification.py          # 用 best_224.pth 的特征
    python 03_biometric_metrics_on_cifar/identification.py 32       # 用 best_32.pth 的特征

输出：
  figures/cmc_cifar10_{尺寸}.png          每类注册 1、5、10、50 张时的 CMC 曲线
  results/identification_{尺寸}.txt       rank-1、rank-5 和完整的 CMC 数值
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
FEAT_DIR = HERE / "features"
FIG_DIR = HERE / "figures"
RESULTS_DIR = HERE / "results"

N_ENROLL = 10                  # 主实验：每类注册 10 张
ENROLL_LIST = (1, 5, 10, 50)   # 小实验：每类注册几张
REPEATS = 10                   # 每种设置用 10 个不同的随机种子（0~9）各划分一次，取平均，减少"抽到哪几张"的运气成分
CLASSIFIER_ACC = {224: 0.9456, 32: 0.7954}   # 上一份报告里分类器的测试准确率，用来对比 rank-1

# 序数配色：注册张数从少到多，蓝色从浅到深
COLORS = {1: "#6da7ec", 5: "#2a78d6", 10: "#184f95", 50: "#0d366b"}


def split_enroll_probe(labels, n_enroll, rng):
    """每类随机取 n_enroll 张做注册样本，其余全部做 probe。返回两组下标"""
    enroll = np.concatenate([rng.choice(np.flatnonzero(labels == c), n_enroll, replace=False)
                             for c in np.unique(labels)])
    probe = np.setdiff1d(np.arange(len(labels)), enroll)
    return enroll, probe


def build_gallery(feats, labels, n_classes):
    """每类的注册特征取平均，再做一次 L2 归一化，得到这个"人"的模板。返回 (类别数, 512)"""
    gallery = np.stack([feats[labels == c].mean(axis=0) for c in range(n_classes)])
    # 几个长度为 1 的向量取平均后，长度会小于 1，所以要重新归一化，点积才仍然等于余弦相似度
    return gallery / np.linalg.norm(gallery, axis=1, keepdims=True)


def compute_ranks(probe_feats, probe_labels, gallery):
    """每个 probe 的正确身份排第几：分数比它高的模板个数 + 1"""
    scores = probe_feats @ gallery.T                               # (probe 数, 类别数)，每行是一个 probe 和所有模板的相似度
    true_s = scores[np.arange(len(scores)), probe_labels]          # 每个 probe 和自己正确身份的相似度
    return (scores > true_s[:, None]).sum(axis=1) + 1              # 用严格的 >：分数完全相等时算 probe 赢（浮点数几乎不会相等）


def cmc_curve(ranks, n_classes):
    """rank-k 识别率 = rank <= k 的 probe 所占比例，k = 1 ~ 类别数"""
    return np.array([(ranks <= k).mean() for k in range(1, n_classes + 1)])


def run_once(feats, labels, n_enroll, seed):
    """一次完整的实验：划分 → 建 gallery → 算 rank → CMC。返回 CMC 和 probe 数"""
    rng = np.random.default_rng(seed)
    n_classes = len(np.unique(labels))
    enroll, probe = split_enroll_probe(labels, n_enroll, rng)
    gallery = build_gallery(feats[enroll], labels[enroll], n_classes)
    ranks = compute_ranks(feats[probe], labels[probe], gallery)
    return cmc_curve(ranks, n_classes), len(probe)


def main():
    img_size = int(sys.argv[1]) if len(sys.argv) > 1 else 224
    feats = np.load(FEAT_DIR / f"feats_test_{img_size}.npy")
    labels = np.load(FEAT_DIR / f"labels_test_{img_size}.npy")
    n_classes = len(np.unique(labels))
    print(f"特征 {feats.shape}，{n_classes} 个身份（类别），每种设置重复 {REPEATS} 次取平均")

    lines = [f"Identification on CIFAR-10 test set, features from best_{img_size}.pth",
             f"Gallery: {n_classes} identities (classes); each setting averaged over {REPEATS} random splits (seeds 0-{REPEATS - 1})",
             f"Classifier test accuracy (for comparison): {CLASSIFIER_ACC[img_size]:.2%}", ""]
    results = {}
    for n in ENROLL_LIST:
        runs = [run_once(feats, labels, n, seed) for seed in range(REPEATS)]
        cmcs = np.stack([c for c, _ in runs])                      # (REPEATS, 类别数)
        mean, std = cmcs.mean(axis=0), cmcs.std(axis=0)
        results[n] = mean
        msg = (f"每类注册 {n:2d} 张：probe {runs[0][1]} 个，"
               f"rank-1 {mean[0]:.2%} ± {std[0]:.2%}，rank-5 {mean[4]:.2%} ± {std[4]:.2%}")
        print(msg)
        lines.append(f"enroll {n:2d}/class, {runs[0][1]} probes: rank-1 {mean[0]:.2%} ± {std[0]:.2%}, "
                     f"rank-5 {mean[4]:.2%} ± {std[4]:.2%}")
        lines.append("  CMC (k=1..{}): ".format(n_classes) + ", ".join(f"{v:.2%}" for v in mean))

    print(f"\n主结果（每类注册 {N_ENROLL} 张）：rank-1 {results[N_ENROLL][0]:.2%}，rank-5 {results[N_ENROLL][4]:.2%}；"
          f"分类器准确率 {CLASSIFIER_ACC[img_size]:.2%}")
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"identification_{img_size}.txt").write_text("\n".join(lines), encoding="utf-8")

    # ===================== 画 CMC =====================
    ks = np.arange(1, n_classes + 1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for n in ENROLL_LIST:
        ax.plot(ks, results[n] * 100, color=COLORS[n], linewidth=2, marker="o", markersize=5,
                label=f"{n} per class (rank-1 {results[n][0]:.2%})")
    ax.axhline(CLASSIFIER_ACC[img_size] * 100, color="#888780", linewidth=1, linestyle="--",
               label=f"classifier test accuracy ({CLASSIFIER_ACC[img_size]:.2%})")
    lowest = min(results[n][0] for n in ENROLL_LIST)
    ax.set_ylim(np.floor(min(lowest, CLASSIFIER_ACC[img_size]) * 100) - 1, 100.5)
    ax.set_xticks(ks)
    ax.set_xlabel("rank k")
    ax.set_ylabel("rank-k identification rate (%)")
    ax.set_title(f"CMC on CIFAR-10 test set (ResNet-18, {img_size}x{img_size} features, 10 identities)")
    ax.grid(True, color="#e5e4df", linewidth=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(title="enrolled images", loc="lower right", frameon=False)
    fig.tight_layout()
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f"cmc_cifar10_{img_size}.png", dpi=150)
    print(f"已保存 figures/cmc_cifar10_{img_size}.png 和 results/identification_{img_size}.txt")


if __name__ == "__main__":
    main()
