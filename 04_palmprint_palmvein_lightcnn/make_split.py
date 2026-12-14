"""阶段 2：按身份（手掌）划分训练 / 验证 / 测试，结果写进 splits/ 并提交到仓库

600 只手掌随机分成 420 / 60 / 120。测试集里的手掌在训练时一张图都不出现。
两组实验（CE、CE + triplet）用同一份划分。已经生成过就不要再运行，除非想换划分。

Usage (from the repository root):
    python 04_palmprint_palmvein_lightcnn/make_split.py
"""
import numpy as np

from palm_data import N_PALMS, SPLIT_DIR

SEED = 0
SIZES = {"train": 420, "val": 60, "test": 120}


def main():
    assert sum(SIZES.values()) == N_PALMS
    palms = np.random.default_rng(SEED).permutation(np.arange(1, N_PALMS + 1))
    SPLIT_DIR.mkdir(exist_ok=True)
    start = 0
    for name, n in SIZES.items():
        ids = sorted(palms[start:start + n].tolist())
        (SPLIT_DIR / f"{name}_ids.txt").write_text("\n".join(map(str, ids)) + "\n")
        print(f"{name}: {len(ids)} 只手掌，前 5 个 {ids[:5]}")
        start += n


if __name__ == "__main__":
    main()
