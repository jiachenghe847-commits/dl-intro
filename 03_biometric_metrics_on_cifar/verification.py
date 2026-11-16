"""第 4 天：Verification（1:1）实验，算 FAR、FRR、EER，画分数分布图、FAR/FRR 曲线和 ROC

每类随机取 200 张、共 2000 张图，两两配对：同类是 genuine，不同类是 impostor。
然后看不同阈值下，系统会犯多少两种错。

Usage (from the repository root, 先运行 extract_features.py 和 extract_features.py 32 生成特征):
    python 03_biometric_metrics_on_cifar/verification.py

输出（224 和 32 两个模型都做）：
  figures/score_dist_{尺寸}.png        genuine 和 impostor 的分数分布
  figures/far_frr_{尺寸}.png           FAR、FRR 随阈值变化，交点是 EER
  figures/roc.png                      两个模型的 ROC 曲线放在同一张图上
  results/verification_{尺寸}.txt      EER、GAR @ FAR、EER 阈值处的 2×2 判定表，以及和注册模板比对时的结果
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from identification import N_ENROLL, build_gallery, split_enroll_probe

HERE = Path(__file__).parent
FEAT_DIR = HERE / "features"
FIG_DIR = HERE / "figures"
RESULTS_DIR = HERE / "results"

SIZES = (224, 32)                       # 两个模型：放大到 224 的主实验，不放大的对比实验
N_PER_CLASS = 200                       # 每类取 200 张，共 2000 张。全部 10000 张会有约 5000 万对，没必要
REPEATS = 10                            # 用 10 个随机种子各抽一次，看结果有多稳定。画图和 2×2 表用种子 0
THRESHOLDS = np.linspace(0, 1, 10001)   # 特征每个分量都 >= 0（见第 2 天笔记），所以相似度只会落在 0 到 1
FAR_TARGETS = (0.01, 0.001)             # 报告 FAR = 1% 和 0.1% 时的 GAR

BLUE, ORANGE = "#2a78d6", "#eb6834"     # 约定：genuine 和 FRR 用蓝色，impostor 和 FAR 用橙色


def sample_scores(feats, labels, n_per_class, rng):
    """每类随机取 n_per_class 张，两两配对。返回 genuine 分数和 impostor 分数"""
    idx = np.concatenate([rng.choice(np.flatnonzero(labels == c), n_per_class, replace=False)
                          for c in np.unique(labels)])
    f, y = feats[idx], labels[idx]
    S = f @ f.T                                 # 相似度矩阵：L2 归一化后，点积就是余弦相似度
    iu = np.triu_indices(len(y), k=1)           # 只取上三角：不和自己比，同一对也不算两次
    same = y[iu[0]] == y[iu[1]]                 # 这一对是不是同一类
    scores = S[iu]
    return scores[same], scores[~same]


def template_scores(feats, labels, n_enroll, rng):
    """另一种配对：probe 和注册模板比（和第 3 天相同的 gallery），而不是单张图和单张图比。
    每个 probe 和自己身份的模板是 genuine，和其他身份的模板是 impostor"""
    enroll, probe = split_enroll_probe(labels, n_enroll, rng)
    gallery = build_gallery(feats[enroll], labels[enroll], len(np.unique(labels)))
    S = feats[probe] @ gallery.T
    is_true = np.zeros_like(S, dtype=bool)
    is_true[np.arange(len(probe)), labels[probe]] = True
    return S[is_true], S[~is_true]


def far_frr(gen, imp, th):
    """每个阈值下的 FAR 和 FRR。先排序再二分查找，扫几千个阈值也只要一瞬间"""
    gen_s, imp_s = np.sort(gen), np.sort(imp)
    frr = np.searchsorted(gen_s, th, side="left") / len(gen)        # genuine 分数 < t 的比例（side="left" 不把等于 t 的算进来）
    far = 1 - np.searchsorted(imp_s, th, side="left") / len(imp)    # impostor 分数 >= t 的比例
    return far, frr


def compute_eer(far, frr, th):
    """找 FAR 和 FRR 最接近的阈值。阈值是离散的，两者不一定正好相等，所以取平均。返回 EER 和对应阈值"""
    i = np.argmin(np.abs(far - frr))
    return (far[i] + frr[i]) / 2, th[i]


def gar_at_far(far, frr, target):
    """FAR 不超过 target 时的 GAR。阈值从低往高扫，FAR 一路下降，第一个不超过 target 的位置就是答案"""
    i = np.argmax(far <= target)
    return 1 - frr[i]


def sklearn_eer(gen, imp):
    """对照检查：用 sklearn 再算一遍 EER。它返回的 fpr 就是 FAR，tpr 就是 GAR"""
    y_true = np.concatenate([np.ones(len(gen)), np.zeros(len(imp))])
    fpr, tpr, _ = roc_curve(y_true, np.concatenate([gen, imp]))
    fnr = 1 - tpr
    i = np.argmin(np.abs(fpr - fnr))
    return (fpr[i] + fnr[i]) / 2


def style_axes(ax):
    ax.grid(True, color="#e5e4df", linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_score_dist(gen, imp, eer_t, img_size):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bins = np.linspace(0, 1, 101)
    # density=True：两个直方图各自归一化，总面积都是 1，所以阈值一侧的面积直接就是 FAR 或 FRR
    ax.hist(imp, bins=bins, density=True, color=ORANGE, alpha=0.15)
    ax.hist(imp, bins=bins, density=True, histtype="step", color=ORANGE, linewidth=2, label=f"impostor ({len(imp):,} pairs)")
    ax.hist(gen, bins=bins, density=True, color=BLUE, alpha=0.15)
    ax.hist(gen, bins=bins, density=True, histtype="step", color=BLUE, linewidth=2, label=f"genuine ({len(gen):,} pairs)")
    ax.axvline(eer_t, color="#444441", linewidth=1, linestyle="--", label=f"EER threshold t = {eer_t:.3f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)     # 顶部留出空白放图例，不压在直方图上
    ax.set_xlabel("cosine similarity score")
    ax.set_ylabel("probability density")
    ax.set_title(f"Score distributions (ResNet-18, {img_size}x{img_size} features)")
    style_axes(ax)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"score_dist_{img_size}.png", dpi=150)
    plt.close(fig)


def plot_far_frr(far, frr, th, eer, eer_t, img_size):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(th, far * 100, color=ORANGE, linewidth=2, label="FAR")
    ax.plot(th, frr * 100, color=BLUE, linewidth=2, label="FRR")
    ax.plot(eer_t, eer * 100, "o", markersize=9, markerfacecolor="white", markeredgecolor="#444441", markeredgewidth=1.5)
    # 文字放在 FRR 曲线右下方的空白处，用一条细线连到交点，不压在曲线上
    ax.annotate(f"EER = {eer:.2%} at t = {eer_t:.3f}", (eer_t, eer * 100), xytext=(eer_t + 0.1, max(eer * 100 - 3, 3)),
                arrowprops={"arrowstyle": "-", "color": "#888780", "shrinkB": 6})
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 100)
    ax.set_xlabel("threshold t")
    ax.set_ylabel("error rate (%)")
    ax.set_title(f"FAR and FRR vs threshold (ResNet-18, {img_size}x{img_size} features)")
    style_axes(ax)
    ax.legend(frameon=False, loc="upper center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"far_frr_{img_size}.png", dpi=150)
    plt.close(fig)


def plot_roc(curves):
    """curves: {尺寸: (far, frr, eer)}。两个模型画在同一张图上比较"""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (img_size, (far, frr, eer)), color in zip(curves.items(), (BLUE, ORANGE)):
        keep = far > 0                          # 对数刻度上画不了 FAR = 0
        ax.plot(far[keep], (1 - frr[keep]) * 100, color=color, linewidth=2, label=f"{img_size}x{img_size} (EER {eer:.2%})")
        ax.plot(eer, (1 - eer) * 100, "o", markersize=9, markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.5)
    ax.set_xscale("log")
    ax.set_xlim(1e-5, 1)
    ax.set_ylim(0, 100)
    ax.set_xlabel("FAR (log scale)")
    ax.set_ylabel("GAR = 1 - FRR (%)")
    ax.set_title("ROC of the two models, seed 0 (hollow circle = EER point)")
    style_axes(ax)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "roc.png", dpi=150)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    curves = {}
    for img_size in SIZES:
        feats = np.load(FEAT_DIR / f"feats_test_{img_size}.npy")
        labels = np.load(FEAT_DIR / f"labels_test_{img_size}.npy")

        # 第一步：10 个种子各抽一次，看 EER 和 GAR 有多稳定
        eers, eer_ts, gars = [], [], {t: [] for t in FAR_TARGETS}
        for seed in range(REPEATS):
            gen, imp = sample_scores(feats, labels, N_PER_CLASS, np.random.default_rng(seed))
            far, frr = far_frr(gen, imp, THRESHOLDS)
            eer, eer_t = compute_eer(far, frr, THRESHOLDS)
            eers.append(eer)
            eer_ts.append(eer_t)
            for t in FAR_TARGETS:
                gars[t].append(gar_at_far(far, frr, t))

        # 对比：probe 和 N_ENROLL 张图平均出的模板比，10 个种子各做一次
        tpl_eers, tpl_ts, tpl_gars = [], [], {t: [] for t in FAR_TARGETS}
        for seed in range(REPEATS):
            tpl_gen, tpl_imp = template_scores(feats, labels, N_ENROLL, np.random.default_rng(seed))
            tpl_far, tpl_frr = far_frr(tpl_gen, tpl_imp, THRESHOLDS)
            tpl_eer, tpl_t = compute_eer(tpl_far, tpl_frr, THRESHOLDS)
            tpl_eers.append(tpl_eer)
            tpl_ts.append(tpl_t)
            for t in FAR_TARGETS:
                tpl_gars[t].append(gar_at_far(tpl_far, tpl_frr, t))

        # 第二步：种子 0 的那一次用来画图、做 2×2 表和对照检查
        gen, imp = sample_scores(feats, labels, N_PER_CLASS, np.random.default_rng(0))
        far, frr = far_frr(gen, imp, THRESHOLDS)
        eer, eer_t = compute_eer(far, frr, THRESHOLDS)
        curves[img_size] = (far, frr, eer)

        ga = int((gen >= eer_t).sum())          # Genuine Accept
        fr = len(gen) - ga                      # False Reject
        fa = int((imp >= eer_t).sum())          # False Accept
        gr = len(imp) - fa                      # Genuine Reject
        n_pairs = len(gen) + len(imp)

        lines = [f"Verification on CIFAR-10 test set, features from best_{img_size}.pth",
                 f"{N_PER_CLASS} images per class, {len(gen):,} genuine pairs, {len(imp):,} impostor pairs",
                 "",
                 f"Score mean ± std: genuine {gen.mean():.3f} ± {gen.std():.3f}, impostor {imp.mean():.3f} ± {imp.std():.3f}",
                 f"EER over {REPEATS} seeds: {np.mean(eers):.2%} ± {np.std(eers):.2%}, threshold {np.mean(eer_ts):.3f} ± {np.std(eer_ts):.3f}"]
        for t in FAR_TARGETS:
            lines.append(f"GAR @ FAR = {t:.1%} over {REPEATS} seeds: {np.mean(gars[t]):.2%} ± {np.std(gars[t]):.2%}")
        lines += ["",
                  f"Probe vs {N_ENROLL}-image template, over {REPEATS} seeds:",
                  f"  EER {np.mean(tpl_eers):.2%} ± {np.std(tpl_eers):.2%}, threshold {np.mean(tpl_ts):.3f} ± {np.std(tpl_ts):.3f}"]
        for t in FAR_TARGETS:
            lines.append(f"  GAR @ FAR = {t:.1%}: {np.mean(tpl_gars[t]):.2%} ± {np.std(tpl_gars[t]):.2%}")
        lines += ["",
                  f"Seed 0: EER {eer:.2%} at t = {eer_t:.4f}; sklearn check: EER {sklearn_eer(gen, imp):.2%}",
                  "",
                  f"Decision table at t = {eer_t:.4f} (seed 0)",
                  f"{'':10s}{'accept':>12s}{'reject':>12s}",
                  f"{'genuine':10s}{ga:12,d}{fr:12,d}",
                  f"{'impostor':10s}{fa:12,d}{gr:12,d}",
                  "",
                  "Why overall accuracy is misleading (seed 0)",
                  f"  accuracy at the EER threshold: {(ga + gr) / n_pairs:.2%}",
                  f"  accuracy when rejecting every pair: {len(imp) / n_pairs:.2%} (but FRR = 100%)",
                  f"  threshold just above the highest impostor score ({imp.max():.4f}): FAR = 0, FRR = {(gen <= imp.max()).mean():.2%}"]
        print("\n".join(lines) + "\n")
        (RESULTS_DIR / f"verification_{img_size}.txt").write_text("\n".join(lines), encoding="utf-8")

        plot_score_dist(gen, imp, eer_t, img_size)
        plot_far_frr(far, frr, THRESHOLDS, eer, eer_t, img_size)

    plot_roc(curves)
    print("已保存 figures/score_dist_*.png、far_frr_*.png、roc.png 和 results/verification_*.txt")


if __name__ == "__main__":
    main()
