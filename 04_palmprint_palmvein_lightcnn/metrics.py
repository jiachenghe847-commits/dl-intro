"""Identification（CMC、rank-k）和 verification（EER、TAR@FAR）

阶段 4 每个 epoch 在验证身份上调用 evaluate()，阶段 5 在测试身份上调用同一个函数。
思路和 03_biometric_metrics_on_cifar/ 里的一样，区别是这里每张 gallery 图都是单独的模板，
不再对一个身份求平均：probe 对某个身份的分数 = 它和这个身份所有 gallery 图里最像的那张的相似度。
"""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader

from palm_data import PalmDataset, tongji_samples

FAR_TARGETS = (0.01, 0.001)


@torch.no_grad()
def embed(backbone, samples, device, batch_size=256):
    """所有图的 512 维 embedding，L2 归一化，返回 numpy 数组。只用 backbone，FC 不参与"""
    backbone.eval()
    loader = DataLoader(PalmDataset(samples), batch_size=batch_size, num_workers=0)
    return torch.cat([F.normalize(backbone(x.to(device)), dim=1).cpu() for x, _, _ in loader]).numpy()


def identification(g_feats, g_ids, p_feats, p_ids, max_rank=20):
    """返回 CMC：cmc[k-1] 是 rank-k 识别率（正确身份排在前 k 名的 probe 比例）"""
    ids = np.unique(g_ids)
    sim = p_feats @ g_feats.T                                          # (probe 数, gallery 图数)
    score = np.stack([sim[:, g_ids == c].max(1) for c in ids], axis=1)  # (probe 数, 身份数)
    ranked = ids[np.argsort(-score, axis=1)]                           # 每个 probe 的身份按分数从高到低
    true_rank = (ranked == p_ids[:, None]).argmax(1)                   # 正确身份排第几（从 0 数）
    return np.array([(true_rank < k).mean() for k in range(1, max_rank + 1)])


def pair_scores(f1, ids1, f2=None, ids2=None):
    """genuine（同一身份）和 impostor（不同身份）配对的相似度

    只给一组：组内两两配对，只取上三角（不和自己比，同一对不算两次）
    给两组：第一组的每张和第二组的每张配对（跨模态用）
    """
    if f2 is None:
        i, j = np.triu_indices(len(ids1), k=1)
        scores = np.einsum("nd,nd->n", f1[i], f1[j])
        same = ids1[i] == ids1[j]
    else:
        scores = (f1 @ f2.T).ravel()
        same = (ids1[:, None] == ids2[None, :]).ravel()
    return scores[same], scores[~same]


def verification(genuine, impostor):
    """EER、TAR@FAR=1% 和 0.1%、ROC 曲线。阈值扫描交给 sklearn 的 roc_curve"""
    y = np.r_[np.ones(len(genuine)), np.zeros(len(impostor))]
    far, tar, thr = roc_curve(y, np.r_[genuine, impostor])
    frr = 1 - tar
    i = np.argmin(np.abs(frr - far))                    # FAR 和 FRR 最接近的阈值
    return {
        "eer": (far[i] + frr[i]) / 2,
        "eer_threshold": thr[i],
        "tar_at_far": {t: float(np.interp(t, far, tar)) for t in FAR_TARGETS},
        "far": far, "tar": tar,
        "n_genuine": len(genuine), "n_impostor": len(impostor),
    }


def evaluate(backbone, palms, device, keep_scores=False):
    """在给定手掌上算三组结果：PP-PP、PV-PV、PP-PV（跨模态）

    identification：session 1 做 gallery，session 2 做 probe（跨模态：PP session 1 → PV session 2）
    verification：这些手掌的所有图两两配对（跨模态：所有 PP 和所有 PV 配对）
    keep_scores=True 时把 genuine、impostor 分数也放进结果（阶段 5 画分数分布、自己扫阈值用）
    """
    samples = tongji_samples(palms)
    feats = embed(backbone, samples, device)
    ids = np.array([s.palm for s in samples])
    mod = np.array([s.modality for s in samples])
    sess = np.array([s.session for s in samples])

    def ident(gm, pm):
        g, p = (mod == gm) & (sess == 1), (mod == pm) & (sess == 2)
        return identification(feats[g], ids[g], feats[p], ids[p])

    def verif(gen, imp):
        r = verification(gen, imp)
        return {**r, "genuine": gen, "impostor": imp} if keep_scores else r

    out = {}
    for name, m in (("PP", 0), ("PV", 1)):
        sel = mod == m
        out[name] = {"cmc": ident(m, m), **verif(*pair_scores(feats[sel], ids[sel]))}
    pp, pv = mod == 0, mod == 1
    out["PP-PV"] = {"cmc": ident(0, 1), **verif(*pair_scores(feats[pp], ids[pp], feats[pv], ids[pv]))}
    return out
