"""Tongji 掌纹（PP）和掌静脉（PV）数据：文件索引、身份划分、PyTorch Dataset

数据在 data/ 里（Ng 老师给的 Dataset_Palmprint.zip 解压后得到，不进 git）：
  PP: data/Tongji_jpg/Tongji_jpg/{手掌号:04d}_{序号:04d}.jpg
      600 只手掌 × 20 张。序号 1–10 是 session 1，11–20 是 session 2
  PV: data/Palmvein_ROI_gray_128x128/Palmvein_ROI_gray_128x128/session{1,2}/{流水号:05d}.bmp
      每个 session 6000 张。流水号 (手掌号 − 1) × 10 + 1 到 手掌号 × 10 属于同一只手掌
都是 128 × 128 灰度 ROI，已经裁好。

文件编号的规律是按 Tongji 数据集的惯例推出来的，check_data.py 用预训练特征验证过。
"""
from collections import namedtuple
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import v2

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
PP_DIR = DATA_DIR / "Tongji_jpg" / "Tongji_jpg"
PV_DIR = DATA_DIR / "Palmvein_ROI_gray_128x128" / "Palmvein_ROI_gray_128x128"
SPLIT_DIR = HERE / "splits"

N_PALMS = 600
PER_SESSION = 10            # 每只手掌每个 session 10 张
MODALITIES = ("PP", "PV")   # Sample.modality 存的是下标：0 = PP，1 = PV
IMG_SIZE = 112              # LightCNN 的输入尺寸

Sample = namedtuple("Sample", "path palm modality session")


def tongji_samples(palms=range(1, N_PALMS + 1)):
    """列出给定手掌的所有图片：每只手掌 PP 20 张 + PV 20 张"""
    samples = []
    for palm in palms:
        for session in (1, 2):
            for j in range(1, PER_SESSION + 1):
                k = (session - 1) * PER_SESSION + j                      # PP 序号 1–20
                samples.append(Sample(PP_DIR / f"{palm:04d}_{k:04d}.jpg", palm, 0, session))
                n = (palm - 1) * PER_SESSION + j                         # PV 流水号
                samples.append(Sample(PV_DIR / f"session{session}" / f"{n:05d}.bmp", palm, 1, session))
    return samples


def load_split(name):
    """读 splits/{name}_ids.txt（name 是 train、val 或 test），返回手掌号列表"""
    return [int(line) for line in (SPLIT_DIR / f"{name}_ids.txt").read_text().split()]


class PalmDataset(Dataset):
    """返回 (图像张量 3×112×112, 标签, 模态下标)

    labels: 手掌号 → 标签 的字典。训练时传入，把训练身份映射到 0..N-1 给交叉熵用；
            不传就直接返回手掌号（验证、测试只需要知道谁和谁是同一身份）
    train:  True 时做数据增强。不做水平翻转：翻转会把左手变成右手
    """

    def __init__(self, samples, labels=None, train=False):
        self.samples = samples
        self.labels = labels
        self.augment = v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)) if train else None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        img = Image.open(s.path).convert("L")
        if self.augment is not None:
            img = self.augment(img)
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32))
        x = ((x - 127.5) / 128).expand(3, -1, -1).contiguous()   # 和 LightCNN 预训练时一样的归一化；灰度复制成 3 通道
        label = self.labels[s.palm] if self.labels is not None else s.palm
        return x, label, s.modality


class PKSampler(Sampler):
    """P×K 采样：每个 batch 随机选 P 只手掌，每只取 K 张（K/2 张 PP + K/2 张 PV）

    普通的随机打乱，一个 batch 里同一身份往往只有一张，triplet 找不到 positive。
    这样采样后，每种模态里每只手掌都至少有 K/2 ≥ 2 张，同模态 triplet 才有 positive。
    一个 epoch 把所有手掌过 repeats 遍；repeats=10 时每只手掌每个 epoch 被抽 10 次 × 4 张，
    大约等于把 40 张图都看一遍。用作 DataLoader 的 batch_sampler
    """

    def __init__(self, samples, P=16, K=4, repeats=10, seed=0):
        assert K % 2 == 0 and K >= 4, "K/2 张 PP + K/2 张 PV，每种至少 2 张"
        self.P, self.K, self.repeats = P, K, repeats
        self.rng = np.random.default_rng(seed)
        self.index = {}                                   # (手掌号, 模态) → 这类图在 samples 里的下标
        for i, s in enumerate(samples):
            self.index.setdefault((s.palm, s.modality), []).append(i)
        self.palms = sorted({s.palm for s in samples})

    def __len__(self):
        return len(self.palms) * self.repeats // self.P

    def __iter__(self):
        order = np.concatenate([self.rng.permutation(self.palms) for _ in range(self.repeats)])
        for b in range(len(self)):
            batch = []
            for palm in order[b * self.P:(b + 1) * self.P]:
                for m in (0, 1):
                    batch += self.rng.choice(self.index[(palm, m)], self.K // 2, replace=False).tolist()
            yield batch
