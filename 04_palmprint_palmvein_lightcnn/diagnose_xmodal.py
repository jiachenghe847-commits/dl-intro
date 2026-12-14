"""阶段 6 诊断：跨模态 triplet 在训练手掌上有没有把 PP 和 PV 拉近？在新手掌上呢？

对 CE、CE + triplet、CE + triplet + 跨模态三个 checkpoint，分别在训练手掌（取前 120 只，和测试集一样多）
和测试手掌上算：
  跨模态 EER、跨模态 rank-1
  同一只手掌 PP-PV 的平均余弦相似度、不同手掌 PP-PV 的平均相似度
训练手掌上明显变好、测试手掌上没变，说明跨模态对齐只是记住了训练手掌，没有学到能推广的规律。

Usage (from the repository root):
    python 04_palmprint_palmvein_lightcnn/diagnose_xmodal.py
"""
import numpy as np

from evaluate import MODELS, load_backbone
from metrics import embed, evaluate
from palm_data import load_split, tongji_samples
from plot_tsne import mean_sims

N = 120


def main():
    device = "cuda"
    sets = {"train (first 120 palms)": load_split("train")[:N], "test (120 palms)": load_split("test")}
    print(f"{'模型':28s} {'手掌':24s} {'跨模态 EER':>10s} {'跨模态 rank-1':>13s} {'PP-PV 同掌':>10s} {'PP-PV 异掌':>10s}")
    for tag, label, _, ckpt in MODELS:
        if ckpt is None:
            continue
        backbone, _ = load_backbone(ckpt, device)
        for name, palms in sets.items():
            r = evaluate(backbone, palms, device)["PP-PV"]
            samples = tongji_samples(palms)
            s = mean_sims(embed(backbone, samples, device), np.array([x.palm for x in samples]),
                          np.array([x.modality for x in samples]))
            print(f"{label:28s} {name:24s} {r['eer']:10.2%} {r['cmc'][0]:13.2%} "
                  f"{s['PP-PV same']:10.3f} {s['PP-PV different']:10.3f}")


if __name__ == "__main__":
    main()
