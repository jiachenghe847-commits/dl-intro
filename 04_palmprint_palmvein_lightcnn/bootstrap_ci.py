"""阶段 5、6：测试集上两个模型的差别是真的，还是换一批手掌就会变？按手掌做 bootstrap

测试集只有 120 只手掌，每个数字都带着"碰巧是这 120 只"的随机性。bootstrap 的做法：
从 120 只手掌里有放回地抽 120 只（有的抽到两三次，有的没抽到），用抽到的手掌重新算 EER 和 rank-1，
重复 1000 次，看数字在多大范围里变。两个模型用同一批抽样（配对），所以还能直接看差值的范围。

抽到 c 次的手掌，它的 genuine 对权重是 c；两只不同手掌之间的 impostor 对权重是 c_a × c_b。
这样不用真的复制图片，只给原来的分数换权重。rank-1 只对 probe 加权，gallery 保持 120 只不变（近似）。

Usage (from the repository root):
    python 04_palmprint_palmvein_lightcnn/bootstrap_ci.py

指标：EER、TAR@FAR=0.1%、rank-1。输出 results/test_bootstrap.csv，并打印 95% 区间
"""
import csv

import numpy as np
import torch

from evaluate import CKPT_DIR, MODELS, PROTOCOLS, RESULTS_DIR, load_backbone
from metrics import embed
from palm_data import load_split, tongji_samples

B = 1000
SEED = 0
METRICS = ("eer", "tar_0.1%", "rank1")
# 两两比较 (前者, 后者)：每对只差一项 loss，差值就是这项 loss 的作用
COMPARISONS = (("ce_triplet", "ce"),                   # 同模态 triplet 的作用
               ("ce_triplet_xmodal", "ce_triplet"))    # 跨模态 triplet 的作用
FAR_LOW = 0.001


def protocol_data(feats, palm, mod, sess, key):
    """一个协议的所有配对分数（带两边的手掌编号）和每个 probe 的 rank-1 对错"""
    gm, pm = {"PP": (0, 0), "PV": (1, 1), "PP-PV": (0, 1)}[key]
    # verification：同模态是组内两两配对（上三角），跨模态是 PP × PV 全部配对
    a = np.where(mod == gm)[0]
    if gm == pm:
        i, j = np.triu_indices(len(a), k=1)
        ia, ib = a[i], a[j]
    else:
        b = np.where(mod == pm)[0]
        ia, ib = np.repeat(a, len(b)), np.tile(b, len(a))
    scores = np.einsum("nd,nd->n", feats[ia], feats[ib])
    # identification：session 1 gallery，session 2 probe，每个身份取最像的那张
    g, p = np.where((mod == gm) & (sess == 1))[0], np.where((mod == pm) & (sess == 2))[0]
    sim = feats[p] @ feats[g].T
    ids = np.unique(palm[g])
    per_id = np.stack([sim[:, palm[g] == c].max(1) for c in ids], axis=1)
    correct = ids[per_id.argmax(1)] == palm[p]
    return scores, palm[ia], palm[ib], correct, palm[p]


class WeightedEER:
    """分数只排一次序；每次 bootstrap 只换权重，用 GPU 上的累加和求 EER"""

    def __init__(self, scores, pa, pb, device):
        order = np.argsort(-scores)                                   # 从高到低
        self.pa = torch.as_tensor(pa[order], device=device)
        self.pb = torch.as_tensor(pb[order], device=device)
        self.gen = self.pa == self.pb

    def __call__(self, c):
        w = c[self.pa] * c[self.pb]                                   # impostor：c_a × c_b
        w = torch.where(self.gen, c[self.pa], w)                      # genuine：c
        tp = torch.cumsum(torch.where(self.gen, w, 0), 0)             # 阈值放在每个分数处，接受它及以上的
        fp = torch.cumsum(torch.where(self.gen, 0, w), 0)
        tar, far = tp / tp[-1], fp / fp[-1]
        k = torch.argmin(torch.abs(far - (1 - tar)))
        eer = ((far[k] + 1 - tar[k]) / 2).item()
        tar_low = tar[far <= FAR_LOW].max().item()                     # FAR 不超过 0.1% 时最高的 TAR
        return eer, tar_low


def main():
    device = "cuda"
    test_palms = load_split("test")
    index = {p: n for n, p in enumerate(test_palms)}                  # 手掌号 → 0..119
    samples = tongji_samples(test_palms)
    palm = np.array([index[s.palm] for s in samples])
    mod = np.array([s.modality for s in samples])
    sess = np.array([s.session for s in samples])

    rng = np.random.default_rng(SEED)
    counts = np.stack([np.bincount(rng.integers(0, len(test_palms), len(test_palms)), minlength=len(test_palms))
                       for _ in range(B)])                            # (B, 120) 每只手掌被抽到几次
    counts_t = torch.as_tensor(counts, device=device, dtype=torch.float64)

    boot = {}                                                         # (模型, 协议) → {"eer": (B,), "rank1": (B,)}
    point = {}
    for tag, label, _, ckpt in MODELS:
        if ckpt is None or not (CKPT_DIR / ckpt).exists():
            continue                                                  # 预训练模型和其他模型差得太远，不用比
        backbone, _ = load_backbone(ckpt, device)
        feats = embed(backbone, samples, device)
        del backbone
        for key, _ in PROTOCOLS:
            scores, pa, pb, correct, probe_palm = protocol_data(feats, palm, mod, sess, key)
            weer = WeightedEER(scores, pa, pb, device)
            ev = np.array([weer(c) for c in counts_t])                # (B, 2)：EER、TAR@FAR=0.1%
            rank1 = (counts[:, probe_palm] * correct).sum(1) / counts[:, probe_palm].sum(1)
            boot[tag, key] = {"eer": ev[:, 0], "tar_0.1%": ev[:, 1], "rank1": rank1}
            e, t = weer(torch.ones(len(test_palms), device=device, dtype=torch.float64))
            point[tag, key] = {"eer": e, "tar_0.1%": t,
                               "rank1": correct.mean()}
            print(f"{label:28s} {key:6s} 完成", flush=True)

    rows = []
    tags = sorted({t for t, _ in boot}, key=[m[0] for m in MODELS].index)
    for tag in tags:                                                  # 每个模型自己的区间
        for key, _ in PROTOCOLS:
            for metric in METRICS:
                v = boot[tag, key][metric]
                rows.append({"model": tag, "vs": "", "protocol": key, "metric": metric, "point": point[tag, key][metric],
                             "ci_low": np.percentile(v, 2.5), "ci_high": np.percentile(v, 97.5)})
    for tag, base in COMPARISONS:                                     # 差值 = tag − base，同一批抽样上相减（配对）
        if tag not in tags or base not in tags:
            continue
        for key, _ in PROTOCOLS:
            for metric in METRICS:
                d = boot[tag, key][metric] - boot[base, key][metric]
                rows.append({"model": tag, "vs": base, "protocol": key, "metric": metric,
                             "point": point[tag, key][metric] - point[base, key][metric],
                             "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5),
                             "frac_better": (d < 0).mean() if metric == "eer" else (d > 0).mean()})

    fields = ["model", "vs", "protocol", "metric", "point", "ci_low", "ci_high", "frac_better"]
    with open(RESULTS_DIR / "test_bootstrap.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    print(f"\n按手掌 bootstrap {B} 次，95% 区间")
    for r in rows:
        if not r["vs"]:
            print(f"{r['model']:18s} {r['protocol']:6s} {r['metric']:8s} {r['point']:7.2%}  [{r['ci_low']:6.2%}, {r['ci_high']:6.2%}]")
    print("\n差值（EER 负数更好，TAR 和 rank-1 正数更好）；最后一列：1000 次里前者更好的比例")
    for r in rows:
        if r["vs"]:
            print(f"{r['model']:18s} − {r['vs']:11s} {r['protocol']:6s} {r['metric']:8s} {r['point']:+7.2%}  "
                  f"[{r['ci_low']:+6.2%}, {r['ci_high']:+6.2%}]  {r['frac_better']:6.1%}")
    print("\nsaved", RESULTS_DIR / "test_bootstrap.csv")


if __name__ == "__main__":
    main()
