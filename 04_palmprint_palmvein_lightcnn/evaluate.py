"""阶段 5：在测试集（120 只手掌，训练和挑 checkpoint 都没用过）上评估，填结果表

三个模型：没有微调的预训练 LightCNN（起点）、CE、CE + triplet。阶段 6 的跨模态 triplet 模型训练好以后
在 MODELS 里加一行再跑一次即可。checkpoint 不存在的模型会跳过。

Usage (from the repository root):
    python 04_palmprint_palmvein_lightcnn/evaluate.py

输出：
  results/test_metrics.csv   每个模型 × 每个协议一行（rank-1、rank-5、EER、TAR@FAR 等）
  figures/test_cmc.png       CMC 曲线（rank 1 到 20）
  figures/test_roc.png       ROC 曲线（FAR 用对数刻度）
  figures/test_scores.png    genuine 和 impostor 分数分布，虚线是 EER 阈值
EER 算两遍：metrics.py 里 sklearn 的 roc_curve，和这里自己扫 20001 个阈值（任务 2 的做法），两者应该一致。
"""
import csv

import matplotlib.pyplot as plt
import numpy as np
import torch

from metrics import FAR_TARGETS, evaluate
from palm_data import HERE, load_split
from pretrained import load_lightcnn29

CKPT_DIR = HERE / "checkpoints"
RESULTS_DIR = HERE / "results"
FIG_DIR = HERE / "figures"

# (tag, 图例名, 颜色, checkpoint 文件；None 表示直接用预训练权重)
MODELS = (
    ("pretrained", "Pretrained only", "#5f5e5a", None),
    ("ce", "CE", "#257de0", "ce_best.pth"),
    ("ce_triplet", "CE + triplet", "#f47230", "ce_triplet_best.pth"),
    ("ce_triplet_xmodal", "CE + triplet + cross-modal", "#00b894", "ce_triplet_xmodal_best.pth"),
)
PROTOCOLS = (("PP", "PP-PP"), ("PV", "PV-PV"), ("PP-PV", "PP-PV (cross-modal)"))
THRESHOLDS = np.linspace(-1, 1, 20001)   # 余弦相似度在 -1 到 1 之间，步长 0.0001


def load_backbone(ckpt, device):
    """先按预训练权重建好 LightCNN，再换成训练好的 backbone 权重。返回 (backbone, 保存时的 epoch)"""
    backbone, _ = load_lightcnn29()
    epoch = 0
    if ckpt is not None:
        # 自己训练时保存的文件，里面有 numpy 数（验证结果），所以不能用 weights_only=True
        ck = torch.load(CKPT_DIR / ckpt, map_location="cpu", weights_only=False)
        backbone.load_state_dict(ck["backbone"])
        epoch = ck["epoch"]
    return backbone.to(device), epoch


def sweep_eer(gen, imp):
    """对照：自己扫阈值算 EER。FRR = genuine 分数 < t 的比例，FAR = impostor 分数 >= t 的比例"""
    frr = np.searchsorted(np.sort(gen), THRESHOLDS, side="left") / len(gen)
    far = 1 - np.searchsorted(np.sort(imp), THRESHOLDS, side="left") / len(imp)
    i = np.argmin(np.abs(far - frr))
    return (far[i] + frr[i]) / 2, THRESHOLDS[i]


def style(ax):
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_cmc(results):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    ranks = np.arange(1, 21)
    for ax, (key, title) in zip(axes, PROTOCOLS):
        for tag, label, color, _ in MODELS:
            if tag in results:
                ax.plot(ranks, results[tag][key]["cmc"] * 100, color=color, lw=2, marker="o", ms=4, label=label)
        ax.set_title(f"CMC, {title}", fontsize=11, loc="left")
        ax.set_xlabel("Rank")
        ax.set_xticks([1, 5, 10, 15, 20])
        style(ax)
    axes[0].set_ylabel("Identification rate (%)")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("Test set, 120 palms: gallery = session 1, probe = session 2 (1200 probes per protocol)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "test_cmc.png", dpi=150)
    plt.close(fig)


def plot_roc(results):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (key, title) in zip(axes, PROTOCOLS):
        for tag, label, color, _ in MODELS:
            if tag in results:
                r = results[tag][key]
                ok = r["far"] > 0                                  # 对数刻度画不了 FAR = 0
                ax.plot(r["far"][ok], r["tar"][ok] * 100, color=color, lw=2, label=f"{label} (EER {r['eer']:.2%})")
        for t in FAR_TARGETS:
            ax.axvline(t, color="#999999", lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_xlim(1e-6, 1)
        ax.set_title(f"ROC, {title}", fontsize=11, loc="left")
        ax.set_xlabel("FAR (log scale; dotted: 1% and 0.1%)")
        ax.legend(frameon=False, loc="upper left" if key == "PP-PV" else "lower right", fontsize=9)
        style(ax)
    axes[0].set_ylabel("TAR (%)")
    fig.suptitle("Test set, 120 palms: all genuine and impostor pairs", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "test_roc.png", dpi=150)
    plt.close(fig)


def plot_scores(results):
    models = [m for m in MODELS if m[0] in results]
    fig, axes = plt.subplots(len(models), 3, figsize=(13, 3 * len(models)), sharex=True)
    bins = np.linspace(-0.4, 1, 141)
    for row, (tag, label, color, _) in zip(axes, models):
        for ax, (key, title) in zip(row, PROTOCOLS):
            r = results[tag][key]
            ax.hist(r["impostor"], bins=bins, density=True, color="#d3d1c7", label="impostor")
            ax.hist(r["genuine"], bins=bins, density=True, color=color, alpha=0.75, label="genuine")
            ax.axvline(r["eer_threshold"], color="#333333", lw=1, ls="--")
            ax.set_title(f"{label}, {title.split()[0]}: EER {r['eer']:.2%} at t = {r['eer_threshold']:.3f}", fontsize=10, loc="left")
            ax.set_yticks([])
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
        row[0].legend(frameon=False, loc="upper left", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Cosine similarity")
    fig.suptitle("Test set score distributions (each histogram normalised to area 1; dashed line: EER threshold)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "test_scores.png", dpi=150)
    plt.close(fig)


def main():
    device = "cuda"
    test_palms = load_split("test")
    print(f"测试集 {len(test_palms)} 只手掌")
    RESULTS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)

    results, rows = {}, []
    for tag, label, _, ckpt in MODELS:
        if ckpt is not None and not (CKPT_DIR / ckpt).exists():
            print(f"跳过 {label}：没有 {ckpt}")
            continue
        backbone, epoch = load_backbone(ckpt, device)
        results[tag] = evaluate(backbone, test_palms, device, keep_scores=True)
        for key, title in PROTOCOLS:
            r = results[tag][key]
            eer_sweep, t_sweep = sweep_eer(r["genuine"], r["impostor"])
            n_probes = len(test_palms) * 10
            rows.append({
                "model": tag, "kept_epoch": epoch, "protocol": title.split()[0],
                "rank1": r["cmc"][0], "rank5": r["cmc"][4], "rank1_errors": round((1 - r["cmc"][0]) * n_probes),
                "n_probes": n_probes, "eer": r["eer"], "eer_sweep": eer_sweep,
                "eer_threshold": r["eer_threshold"], "eer_threshold_sweep": t_sweep,
                "tar_far_1e-2": r["tar_at_far"][0.01], "tar_far_1e-3": r["tar_at_far"][0.001],
                "n_genuine": r["n_genuine"], "n_impostor": r["n_impostor"],
            })
        del backbone
        torch.cuda.empty_cache()

    with open(RESULTS_DIR / "test_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, (float, np.floating)) else v) for k, v in row.items()})

    plot_cmc(results)
    plot_roc(results)
    plot_scores(results)

    print(f"\n{'模型':12s} {'协议':6s} {'rank-1':>8s} {'错几个':>6s} {'rank-5':>8s} {'EER':>7s} {'EER(扫)':>8s} "
          f"{'阈值':>7s} {'TAR@1%':>8s} {'TAR@0.1%':>9s}  genuine / impostor 对数")
    for r in rows:
        print(f"{r['model']:12s} {r['protocol']:6s} {r['rank1']:8.2%} {r['rank1_errors']:6d} {r['rank5']:8.2%} "
              f"{r['eer']:7.2%} {r['eer_sweep']:8.2%} {r['eer_threshold']:7.3f} {r['tar_far_1e-2']:8.2%} "
              f"{r['tar_far_1e-3']:9.2%}  {r['n_genuine']} / {r['n_impostor']}")
    print("\nsaved", RESULTS_DIR / "test_metrics.csv", "and figures/test_{cmc,roc,scores}.png")


if __name__ == "__main__":
    main()
