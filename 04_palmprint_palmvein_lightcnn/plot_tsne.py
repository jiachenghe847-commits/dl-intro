"""阶段 6：t-SNE 看同一只手掌的 PP 和 PV 在特征空间里是不是聚到了一起

取 8 只测试手掌（种子 0 随机挑），每只 20 张 PP + 20 张 PV，用 t-SNE 降到 2 维。
颜色 = 手掌，形状 = 模态（三角形 PP，叉号 PV）。每个模型单独做一次 t-SNE。

t-SNE 只保留"谁和谁近"，不保留距离的大小，两张图之间的远近也不能直接比。所以同时打印
全部 120 只测试手掌上的平均余弦相似度，作为可以比较的数字：
  同一只手掌：PP-PP、PV-PV、PP-PV（跨模态）
  不同手掌：PP-PV
"PP-PV 同一只手掌"和"PP-PP 同一只手掌"差得越多，说明两种模态之间的距离越大。

Usage (from the repository root):
    python 04_palmprint_palmvein_lightcnn/plot_tsne.py

输出 figures/tsne.png，并打印相似度表
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE

from evaluate import CKPT_DIR, FIG_DIR, MODELS, load_backbone
from metrics import embed
from palm_data import load_split, tongji_samples

N_PALMS = 8
SEED = 0
# 8 个分类色（顺序固定）
PALM_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")


def mean_sims(feats, palm, mod):
    """全部测试图上的平均余弦相似度：同一只手掌的 PP-PP、PV-PV、PP-PV，不同手掌的 PP-PV"""
    pp, pv = mod == 0, mod == 1
    same = palm[:, None] == palm[None, :]
    off_diag = ~np.eye(len(palm), dtype=bool)
    sim = feats @ feats.T
    return {
        "PP-PP same": sim[np.ix_(pp, pp)][(same & off_diag)[np.ix_(pp, pp)]].mean(),
        "PV-PV same": sim[np.ix_(pv, pv)][(same & off_diag)[np.ix_(pv, pv)]].mean(),
        "PP-PV same": sim[np.ix_(pp, pv)][same[np.ix_(pp, pv)]].mean(),
        "PP-PV different": sim[np.ix_(pp, pv)][~same[np.ix_(pp, pv)]].mean(),
    }


def main():
    device = "cuda"
    test_palms = load_split("test")
    samples = tongji_samples(test_palms)
    palm = np.array([s.palm for s in samples])
    mod = np.array([s.modality for s in samples])
    shown = np.random.default_rng(SEED).choice(test_palms, N_PALMS, replace=False)
    sel = np.isin(palm, shown)

    models = [m for m in MODELS if m[3] is None or (CKPT_DIR / m[3]).exists()]
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4.6))
    sims = {}
    for ax, (tag, label, _, ckpt) in zip(axes, models):
        backbone, _ = load_backbone(ckpt, device)
        feats = embed(backbone, samples, device)
        del backbone
        sims[label] = mean_sims(feats, palm, mod)
        xy = TSNE(n_components=2, perplexity=20, init="pca", random_state=SEED).fit_transform(feats[sel])
        for k, p in enumerate(shown):
            for m, marker, size in ((0, "^", 28), (1, "x", 30)):
                idx = (palm[sel] == p) & (mod[sel] == m)
                ax.scatter(xy[idx, 0], xy[idx, 1], marker=marker, s=size, color=PALM_COLORS[k],
                           linewidths=1.6 if m == 1 else 0.6, edgecolors="white" if m == 0 else None)
        s = sims[label]
        ax.set_title(f"{label}\nsame palm: PP-PP {s['PP-PP same']:.2f}, PP-PV {s['PP-PV same']:.2f}",
                     fontsize=10, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#d3d1c7")

    handles = [Line2D([], [], marker="^", ls="", color="#5f5e5a", label="palmprint (PP)"),
               Line2D([], [], marker="x", ls="", color="#5f5e5a", mew=1.6, label="palm vein (PV)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    fig.suptitle(f"t-SNE of {N_PALMS} test palms (colour = palm, 20 PP + 20 PV each); "
                 "titles: mean cosine similarity over all 120 test palms", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = FIG_DIR / "tsne.png"
    fig.savefig(out, dpi=150)
    print("saved", out)

    keys = ("PP-PP same", "PV-PV same", "PP-PV same", "PP-PV different")
    print(f"\n全部 120 只测试手掌上的平均余弦相似度\n{'模型':28s}" + "".join(f"{k:>17s}" for k in keys))
    for label, s in sims.items():
        print(f"{label:28s}" + "".join(f"{s[k]:17.3f}" for k in keys))


if __name__ == "__main__":
    main()
