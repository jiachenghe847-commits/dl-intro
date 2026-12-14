"""阶段 4：把两组实验每个 epoch 的记录画成曲线

Usage (from the repository root, 先跑完 train.py 和 train.py --triplet):
    python 04_palmprint_palmvein_lightcnn/plot_history.py

输出 figures/train_curves.png，四张小图共用横轴（epoch）：
  训练 loss（对数刻度）、验证 EER PP、验证 EER PV、验证 EER 跨模态 PP-PV
每张图里每个模型一条线：CE（蓝）、CE + triplet（橙）、再加跨模态 triplet（青，阶段 6），圆点标出保存下来的那个 epoch（验证平均 EER 最低）
"""
import csv

import matplotlib.pyplot as plt
import numpy as np

from palm_data import HERE

RESULTS_DIR = HERE / "results"
FIG_DIR = HERE / "figures"
RUNS = (("ce", "CE", "#257de0"), ("ce_triplet", "CE + triplet", "#f47230"),
        ("ce_triplet_xmodal", "CE + triplet + cross-modal", "#00b894"))
PANELS = (("loss", "Training loss (log scale)"), ("val_eer_pp", "Validation EER, PP-PP (%)"),
          ("val_eer_pv", "Validation EER, PV-PV (%)"), ("val_eer_cross", "Validation EER, PP-PV (%)"))


def load(tag):
    with open(RESULTS_DIR / f"history_{tag}.csv") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def main():
    FIG_DIR.mkdir(exist_ok=True)
    runs = tuple(r for r in RUNS if (RESULTS_DIR / f"history_{r[0]}.csv").exists())   # 没训练的跳过
    hist = {tag: load(tag) for tag, _, _ in runs}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, (key, title) in zip(axes.ravel(), PANELS):
        points = []                                              # 每个模型保存下来的那个点 (epoch, y)
        for tag, label, color in runs:
            h = hist[tag]
            y = h[key] if key == "loss" else h[key] * 100
            ok = ~np.isnan(y)                                    # epoch 0 没有训练 loss
            ax.plot(h["epoch"][ok], y[ok], color=color, lw=2, label=label)
            best = int(np.nanargmin(h["val_eer_mean"]))          # 保存下来的 epoch
            ax.plot(h["epoch"][best], y[best], "o", ms=8, color=color, mec="white", mew=2, zorder=3)
            points.append((h["epoch"][best], y[best]))
        if key != "loss":
            for e, v in points:                                  # 附近（3 个 epoch 内）有更高的点就把数字写在下面，避免重叠
                below = any(abs(e2 - e) <= 3 and v2 > v for e2, v2 in points)
                ax.annotate(f"{v:.2f}%", (e, v), xytext=(6, -14 if below else 8),
                            textcoords="offset points", fontsize=9, color="#333333")
        if key == "loss":
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, None)
            ax.set_ylim(0, min(ax.get_ylim()[1], np.nanmax([hist[t][key][1:] for t, _, _ in runs]) * 100 * 1.6))
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.axvline(10, color="#999999", lw=1, ls=":")              # 学习率乘 0.1 的位置
        ax.axvline(20, color="#999999", lw=1, ls=":")
    for ax in axes[1]:
        ax.set_xlabel("Epoch (dotted lines: learning rate × 0.1)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("LightCNN-29 on Tongji: dots mark the kept checkpoint (lowest mean validation EER)", fontsize=12)
    fig.tight_layout()
    out = FIG_DIR / "train_curves.png"
    fig.savefig(out, dpi=150)
    print("saved", out)

    for tag, label, _ in runs:
        h = hist[tag]
        b = int(np.nanargmin(h["val_eer_mean"]))
        print(f"{label:28s} 保存的 epoch {int(h['epoch'][b]):2d}：验证 EER PP {h['val_eer_pp'][b]:.2%}  PV {h['val_eer_pv'][b]:.2%}  "
              f"平均 {h['val_eer_mean'][b]:.2%}  跨模态 {h['val_eer_cross'][b]:.2%}  rank-1 PP {h['val_rank1_pp'][b]:.2%}  PV {h['val_rank1_pv'][b]:.2%}")


if __name__ == "__main__":
    main()
