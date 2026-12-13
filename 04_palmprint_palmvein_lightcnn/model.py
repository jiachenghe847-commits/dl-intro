"""阶段 3：模型和两种 loss

训练：图像 → LightCNN → 512 维 embedding ─┬→ FC（训练身份数）→ 交叉熵
                                          └→ L2 归一化 → batch-hard triplet（PP、PV 各算一次）
测试：图像 → LightCNN → 512 维 embedding → L2 归一化 → 比余弦相似度（FC 丢掉）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from pretrained import FEAT_DIM, load_lightcnn29


class PalmNet(nn.Module):
    def __init__(self, num_ids, pretrained=True):
        super().__init__()
        if pretrained:
            self.backbone, _ = load_lightcnn29()
        else:
            from LightCNN import LightCNN
            self.backbone = LightCNN(depth=29, drop_ratio=0.2, out_h=7, out_w=7, feat_dim=FEAT_DIM)
        self.fc = nn.Linear(FEAT_DIM, num_ids)    # 新的分类层，只在训练时用

    def forward(self, x):
        emb = self.backbone(x)
        return emb, self.fc(emb)


def batch_hard_triplet(emb, labels, margin=0.3):
    """batch-hard triplet：每个 anchor 取同一身份里最远的 positive、别的身份里最近的 negative

    L = mean( max(0, d(a,p) − d(a,n) + margin) )，d 是余弦距离 1 − cos，范围 0 到 2
    """
    emb = F.normalize(emb, dim=1)
    dist = 1 - emb @ emb.T                                         # (B, B) 两两余弦距离
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    d_ap = dist.masked_fill(~same | eye, -1).max(dim=1).values     # 最难的 positive：最远的同身份
    d_an = dist.masked_fill(same, 9).min(dim=1).values             # 最难的 negative：最近的不同身份
    return F.relu(d_ap - d_an + margin).mean()


def same_modality_triplet(emb, labels, modality, margin=0.3):
    """必做部分的 triplet：PP 只和 PP 比，PV 只和 PV 比，两项相加"""
    return sum(batch_hard_triplet(emb[modality == m], labels[modality == m], margin) for m in (0, 1))


def cross_modal_triplet(emb, labels, modality, margin=0.3):
    """阶段 6 的跨模态 triplet：anchor 是一种模态，positive 和 negative 都从另一种模态里找

    PP → PV：anchor 是掌纹，positive 是同一只手掌里最远的掌静脉，negative 是别的手掌里最近的掌静脉
    PV → PP：反过来再算一次，两项相加（这样两种模态都被往对方拉，而不是只动一边）
    """
    emb = F.normalize(emb, dim=1)

    def one_way(a, o):
        dist = 1 - emb[a] @ emb[o].T                                # (anchor 数, 另一模态数)
        same = labels[a][:, None] == labels[o][None, :]
        d_ap = dist.masked_fill(~same, -1).max(dim=1).values       # 不是同一组图，不用排除自己
        d_an = dist.masked_fill(same, 9).min(dim=1).values
        return F.relu(d_ap - d_an + margin).mean()

    pp, pv = modality == 0, modality == 1
    return one_way(pp, pv) + one_way(pv, pp)


def make_optimizer(model, lr=0.01, fc_lr=0.1):
    """backbone 已经预训练过，学习率小；新的 FC 从零学，学习率大 10 倍"""
    return torch.optim.SGD([
        {"params": model.backbone.parameters(), "lr": lr},
        {"params": model.fc.parameters(), "lr": fc_lr},
    ], momentum=0.9, weight_decay=5e-4)
