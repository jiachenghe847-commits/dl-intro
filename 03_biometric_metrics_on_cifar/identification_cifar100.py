"""第 5 天：用模型没见过的身份做识别。CIFAR-100 的 100 个类别当成 100 个"新人"，不训练任何东西

每类 10 张求平均做模板，其余 90 张做 probe（共 9000 个），算 CMC，k = 1 ~ 100。
还做一个对照：从 CIFAR-100 随机挑 10 类，身份数和 CIFAR-10 一样多，这样才能把"身份变多"和"没见过"分开看。

Usage (from the repository root, 先运行 extract_features.py 生成 CIFAR-10 和 CIFAR-100 的特征):
    python 03_biometric_metrics_on_cifar/identification_cifar100.py

输出（224 和 32 两个模型都做）：
  figures/cmc_cifar100_{尺寸}.png          CIFAR-100 和 CIFAR-10 的 CMC 画在同一张图上
  results/identification_cifar100_{尺寸}.txt   rank-k、对照实验、EER、每类结果和最容易混淆的类别
"""
import pickle
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from identification import N_ENROLL, build_gallery, compute_ranks, cmc_curve, run_once, split_enroll_probe
from verification import (BLUE, FAR_TARGETS, ORANGE, THRESHOLDS, compute_eer, far_frr, gar_at_far, sample_scores,
                          sklearn_eer, style_axes, template_scores)

HERE = Path(__file__).parent
FEAT_DIR = HERE / "features"
FIG_DIR = HERE / "figures"
RESULTS_DIR = HERE / "results"
CIFAR100_DIR = HERE.parent / "02_cifar10_resnet18_finetune" / "data" / "cifar-100-python"

SIZES = (224, 32)
REPEATS = 10              # 和第 3、4 天一样，10 个随机种子各划分一次，取平均
SUBSET_REPEATS = 100      # 对照实验：挑哪 10 类影响很大，所以多挑几次
SUBSET_IDS = 10           # 对照实验的身份数，和 CIFAR-10 相同
N_PER_CLASS = 20          # verification 每类取 20 张，共 2000 张，和第 4 天的图片总数相同
RANKS_TO_REPORT = (1, 5, 10, 20, 50)
CIFAR10_NAMES = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
# 语义上和 CIFAR-10 相近的类别（计划第 4 个思考题），括号里是相近的 CIFAR-10 类别
SIMILAR = {"pickup_truck": "truck/car", "bus": "truck/car", "streetcar": "truck/car", "tank": "truck", "tractor": "truck",
           "train": "truck", "rocket": "plane", "lion": "cat", "tiger": "cat", "leopard": "cat",
           "fox": "dog", "wolf": "dog", "cattle": "horse/deer", "camel": "horse/deer"}


def load_cifar100_names():
    """读 CIFAR-100 自带的元数据：100 个类别名、20 个大类名，以及每个类别属于哪个大类"""
    with open(CIFAR100_DIR / "meta", "rb") as f:
        meta = pickle.load(f, encoding="latin1")
    with open(CIFAR100_DIR / "test", "rb") as f:
        test = pickle.load(f, encoding="latin1")
    fine_to_coarse = dict(zip(test["fine_labels"], test["coarse_labels"]))
    coarse = np.array([fine_to_coarse[i] for i in range(100)])
    return meta["fine_label_names"], meta["coarse_label_names"], coarse


def run_detail(feats, labels, n_enroll, seed):
    """和 run_once 同样的划分，但把每个 probe 的 rank 和系统认成的身份都留下来，用于按类别分析"""
    rng = np.random.default_rng(seed)
    enroll, probe = split_enroll_probe(labels, n_enroll, rng)
    gallery = build_gallery(feats[enroll], labels[enroll], len(np.unique(labels)))
    ranks = compute_ranks(feats[probe], labels[probe], gallery)
    top1 = (feats[probe] @ gallery.T).argmax(axis=1)
    return labels[probe], ranks, top1


def subset_cmc(feats, labels, n_ids, n_enroll, seed):
    """对照实验：随机挑 n_ids 类，只在这几类里做 identification，返回 CMC（k = 1 ~ n_ids）"""
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(np.unique(labels), n_ids, replace=False))
    mask = np.isin(labels, chosen)
    remapped = np.searchsorted(chosen, labels[mask])      # 类别编号改成 0 ~ n_ids-1，gallery 的下标才对得上
    return run_once(feats[mask], remapped, n_enroll, seed)[0]


def verification_summary(score_fn, n):
    """10 个种子各算一次 EER 和 GAR。score_fn(rng) 返回 genuine 和 impostor 分数"""
    eers, ts, gars = [], [], {t: [] for t in FAR_TARGETS}
    for seed in range(REPEATS):
        gen, imp = score_fn(np.random.default_rng(seed))
        far, frr = far_frr(gen, imp, THRESHOLDS)
        eer, t = compute_eer(far, frr, THRESHOLDS)
        eers.append(eer)
        ts.append(t)
        for target in FAR_TARGETS:
            gars[target].append(gar_at_far(far, frr, target))
    lines = [f"{n}: {len(gen):,} genuine, {len(imp):,} impostor",
             f"  EER {np.mean(eers):.2%} ± {np.std(eers):.2%}, threshold {np.mean(ts):.3f}"]
    lines += [f"  GAR @ FAR = {t:.1%}: {np.mean(gars[t]):.2%} ± {np.std(gars[t]):.2%}" for t in FAR_TARGETS]
    return lines, gen, imp


def plot_cmc(cmc100, cmc10, cmc_sub, img_size):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    k100 = np.arange(1, len(cmc100) + 1)
    k10 = np.arange(1, len(cmc10) + 1)
    ax.plot(k10, cmc10 * 100, color=ORANGE, linewidth=2, marker="o", markersize=4,
            label=f"CIFAR-10, seen, 10 IDs (rank-1 {cmc10[0]:.1%})")
    ax.plot(k10, cmc_sub * 100, color=BLUE, linewidth=2, linestyle="--", marker="o", markersize=4,
            label=f"CIFAR-100, unseen, 10 random IDs (rank-1 {cmc_sub[0]:.1%})")
    ax.plot(k100, cmc100 * 100, color=BLUE, linewidth=2,
            label=f"CIFAR-100, unseen, 100 IDs (rank-1 {cmc100[0]:.1%})")
    ax.plot(k100, k100 / len(k100) * 100, color="#888780", linewidth=1, linestyle=":",
            label="random guess, 100 IDs (rank-1 1.0%)")
    ax.set_xscale("log")
    ticks = [1, 2, 5, 10, 20, 50, 100]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.9, 110)                # 两边留一点空，k = 1 的点不会被坐标轴切掉
    ax.set_ylim(0, 102)
    ax.set_xlabel("rank k (log scale)")
    ax.set_ylabel("rank-k identification rate (%)")
    ax.set_title(f"CMC: seen vs unseen identities (ResNet-18, {img_size}x{img_size} features)")
    style_axes(ax)
    # 两个模型的曲线位置不同，图里没有一处对两张图都空白，所以图例放在坐标轴下方
    # handlelength 拉长图例里的线段，否则短短一段看不出是虚线
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9, handlelength=5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"cmc_cifar100_{img_size}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def analyse(img_size, names, coarse_names, coarse):
    feats = np.load(FEAT_DIR / f"feats_cifar100_{img_size}.npy")
    labels = np.load(FEAT_DIR / f"labels_cifar100_{img_size}.npy")
    preds = np.load(FEAT_DIR / f"preds_cifar100_{img_size}.npy")
    assert feats.shape == (10000, 512) and all(np.bincount(labels) == 100), "CIFAR-100 测试集应该每类 100 张"

    lines = [f"Identification on unseen identities: CIFAR-100 test set, features from best_{img_size}.pth (no training)",
             f"100 identities, {N_ENROLL} images per class enrolled, 90 per class as probes; {REPEATS} random splits", ""]

    # ===== 主实验：100 个身份 =====
    cmcs = np.stack([run_once(feats, labels, N_ENROLL, s)[0] for s in range(REPEATS)])
    cmc100, std100 = cmcs.mean(axis=0), cmcs.std(axis=0)
    for k in RANKS_TO_REPORT:
        lines.append(f"rank-{k:<3d} {cmc100[k - 1]:.2%} ± {std100[k - 1]:.2%}   (random guess {k / 100:.0%})")
    k90 = int(np.argmax(cmc100 >= 0.9)) + 1
    lines.append(f"Smallest k with rank-k >= 90%: {k90}")
    lines.append("CMC (k=1..100): " + ", ".join(f"{v:.2%}" for v in cmc100))

    # ===== 对比：第 3 天的 CIFAR-10，同样每类注册 10 张 =====
    c10_feats = np.load(FEAT_DIR / f"feats_test_{img_size}.npy")
    c10_labels = np.load(FEAT_DIR / f"labels_test_{img_size}.npy")
    cmc10 = np.stack([run_once(c10_feats, c10_labels, N_ENROLL, s)[0] for s in range(REPEATS)]).mean(axis=0)

    # ===== 对照：CIFAR-100 随机挑 10 类，身份数和 CIFAR-10 一样 =====
    subs = np.stack([subset_cmc(feats, labels, SUBSET_IDS, N_ENROLL, s) for s in range(SUBSET_REPEATS)])
    cmc_sub = subs.mean(axis=0)
    lines += ["",
              f"CIFAR-10, seen, 10 identities: rank-1 {cmc10[0]:.2%}, rank-5 {cmc10[4]:.2%}",
              f"CIFAR-100, unseen, {SUBSET_IDS} random identities ({SUBSET_REPEATS} draws): "
              f"rank-1 {cmc_sub[0]:.2%} ± {subs[:, 0].std():.2%} (min {subs[:, 0].min():.2%}, max {subs[:, 0].max():.2%}), "
              f"rank-5 {cmc_sub[4]:.2%}"]

    # ===== Verification =====
    lines.append("")
    single, gen, imp = verification_summary(lambda r: sample_scores(feats, labels, N_PER_CLASS, r),
                                            f"Single image vs single image, {N_PER_CLASS} images per class")
    lines += single
    far, frr = far_frr(gen, imp, THRESHOLDS)   # gen, imp 是最后一个种子的；sklearn 对照要用同一批分数
    lines.append(f"  Check on the last seed: EER {compute_eer(far, frr, THRESHOLDS)[0]:.2%}, sklearn {sklearn_eer(gen, imp):.2%}")
    lines.append(f"  Score mean ± std: genuine {gen.mean():.3f} ± {gen.std():.3f}, impostor {imp.mean():.3f} ± {imp.std():.3f}")
    tpl, _, _ = verification_summary(lambda r: template_scores(feats, labels, N_ENROLL, r),
                                     f"Probe vs {N_ENROLL}-image template")
    lines += tpl

    # ===== 按类别看 =====
    hits = np.zeros(100)
    confusion = Counter()
    wrong = same_super = probes = 0
    for seed in range(REPEATS):
        y, ranks, top1 = run_detail(feats, labels, N_ENROLL, seed)
        assert np.array_equal(ranks == 1, top1 == y), "rank = 1 和 argmax 认对应该是同一件事"
        probes += len(y)
        np.add.at(hits, y, ranks == 1)
        bad = ranks != 1
        wrong += bad.sum()
        same_super += (coarse[y[bad]] == coarse[top1[bad]]).sum()
        confusion.update(zip(y[bad].tolist(), top1[bad].tolist()))
    per_class = hits / (90 * REPEATS)
    assert np.isclose(per_class.mean(), cmc100[0]), "每类结果的平均应该等于 rank-1"
    order = np.argsort(per_class)[::-1]

    lines += ["", f"Per-class rank-1: median {np.median(per_class):.2%}"]
    lines.append("Best 10:  " + ", ".join(f"{names[i]} {per_class[i]:.1%}" for i in order[:10]))
    lines.append("Worst 10: " + ", ".join(f"{names[i]} {per_class[i]:.1%}" for i in order[-10:]))

    lines += ["", f"Errors landing in the same superclass: {same_super / wrong:.2%} (random would be 4/99 = {4 / 99:.2%})"]
    lines.append("Most common confusions (true -> recognised as, share of that class's probes):")
    for (t, p), c in confusion.most_common(15):
        lines.append(f"  {names[t]} -> {names[p]}: {c / (90 * REPEATS):.1%}"
                     f"{' [same superclass: ' + coarse_names[coarse[t]] + ']' if coarse[t] == coarse[p] else ''}")

    # ===== 语义相近的类别，以及原来的 fc 把它们判成什么 =====
    lines += ["", "Classes semantically close to CIFAR-10 (rank-1 among 100, what the old fc calls them):"]
    rank_of = {c: r + 1 for r, c in enumerate(order)}
    share = np.stack([np.bincount(preds[labels == c], minlength=10) / 100 for c in range(100)])
    for name, near in SIMILAR.items():
        i = names.index(name)
        best = share[i].argmax()
        lines.append(f"  {name:13s} near {near:11s} rank-1 {per_class[i]:6.1%}  (#{rank_of[i]:3d} of 100)   "
                     f"fc says {CIFAR10_NAMES[best]} {share[i, best]:.0%}")
    sim_idx = [names.index(n) for n in SIMILAR]
    rest = np.setdiff1d(np.arange(100), sim_idx)
    lines.append(f"  Mean rank-1: these {len(sim_idx)} classes {per_class[sim_idx].mean():.2%}, other {len(rest)} classes {per_class[rest].mean():.2%}")

    # 同一个 CIFAR-10 类别下面挤了多少个 CIFAR-100 类别？
    dominant = share.argmax(axis=1)
    lines += ["", "How many CIFAR-100 classes have each CIFAR-10 class as the old fc's most common prediction:"]
    lines.append("  " + ", ".join(f"{CIFAR10_NAMES[c]} {(dominant == c).sum()}" for c in range(10)))
    purity = share.max(axis=1)
    lines.append(f"  Correlation between fc purity and per-class rank-1: {np.corrcoef(purity, per_class)[0, 1]:.2f}")

    print("\n".join(lines) + "\n")
    (RESULTS_DIR / f"identification_cifar100_{img_size}.txt").write_text("\n".join(lines), encoding="utf-8")
    plot_cmc(cmc100, cmc10, cmc_sub, img_size)


def main():
    FIG_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    names, coarse_names, coarse = load_cifar100_names()
    for img_size in SIZES:
        analyse(img_size, names, coarse_names, coarse)
    print("已保存 figures/cmc_cifar100_*.png 和 results/identification_cifar100_*.txt")


if __name__ == "__main__":
    main()
