"""阶段 2：检查 Tongji 数据，并用预训练 LightCNN（还没在掌纹上训练过）验证文件编号的规律

1. 24000 个文件是否都在，尺寸是否都是 128 × 128 灰度
2. 文件编号规律对不对：如果 palm_data.py 里"哪些文件属于同一只手掌"推错了，
   session 1 → session 2 的 rank-1 会接近瞎猜（1/600 ≈ 0.17%）。远高于瞎猜就说明推对了
3. 同一个手掌号的 PP 和 PV 是不是同一只手：PP 做 gallery、PV 做 probe，
   和"故意把 PV 的手掌号错开一位"的对照组比。真实配对明显更好，才说明是同一只手

全部 600 只手掌都用上（只是检查数据，不报告结果，所以不涉及测试集泄漏）。

Usage (from the repository root):
    python 04_palmprint_palmvein_lightcnn/check_data.py
"""
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from palm_data import N_PALMS, PalmDataset, tongji_samples
from pretrained import load_lightcnn29


def check_files(samples):
    missing = [s.path for s in samples if not s.path.exists()]
    print(f"共 {len(samples)} 个文件，缺 {len(missing)} 个", missing[:3])
    shapes = Counter()
    for s in samples:
        with Image.open(s.path) as im:
            shapes[(im.size, im.mode)] += 1
    print("尺寸和模式:", dict(shapes))
    assert not missing


@torch.no_grad()
def extract(samples, device):
    model, _ = load_lightcnn29()
    model.to(device).eval()
    loader = DataLoader(PalmDataset(samples), batch_size=256, num_workers=0)
    feats = [F.normalize(model(x.to(device)), dim=1).cpu() for x, _, _ in loader]
    return torch.cat(feats).numpy()


def rank1(feats, palms, gallery_mask, probe_mask, probe_palms=None):
    """gallery：每只手掌的图取平均作为模板。返回 probe 的 rank-1 识别率"""
    g_palms = np.unique(palms[gallery_mask])
    templates = np.stack([feats[gallery_mask & (palms == p)].mean(0) for p in g_palms])
    templates /= np.linalg.norm(templates, axis=1, keepdims=True)
    pred = g_palms[(feats[probe_mask] @ templates.T).argmax(1)]
    truth = palms[probe_mask] if probe_palms is None else probe_palms
    return (pred == truth).mean()


def main():
    samples = tongji_samples()
    check_files(samples)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    feats = extract(samples, device)
    palms = np.array([s.palm for s in samples])
    mod = np.array([s.modality for s in samples])
    sess = np.array([s.session for s in samples])
    PP, PV = mod == 0, mod == 1
    S1, S2 = sess == 1, sess == 2

    print(f"\n预训练 LightCNN（人脸权重，没在掌纹上训练），600 只手掌，瞎猜的 rank-1 = {1 / N_PALMS:.2%}")
    print(f"PP session 1 → session 2   rank-1 = {rank1(feats, palms, PP & S1, PP & S2):.2%}")
    print(f"PV session 1 → session 2   rank-1 = {rank1(feats, palms, PV & S1, PV & S2):.2%}")
    cross = rank1(feats, palms, PP & S1, PV & S2)
    shifted = palms[PV & S2] % N_PALMS + 1          # 对照组：PV 的手掌号错开一位（600 接回 1）
    control = rank1(feats, palms, PP & S1, PV & S2, probe_palms=shifted)
    print(f"PP s1 → PV s2（跨模态）     rank-1 = {cross:.2%}")
    print(f"  对照：PV 手掌号错开一位   rank-1 = {control:.2%}")


if __name__ == "__main__":
    main()
