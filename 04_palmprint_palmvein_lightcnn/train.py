"""阶段 4：训练两组实验，每个 epoch 在验证身份上算 EER，保留验证 EER 最低的 checkpoint

两组除了 loss 完全一样：同一份划分、同一个 P×K sampler、同样的超参数和随机种子。

Usage (from the repository root):
    python 04_palmprint_palmvein_lightcnn/train.py              # 只用交叉熵（基线）
    python 04_palmprint_palmvein_lightcnn/train.py --triplet    # 交叉熵 + 同模态 triplet
    python 04_palmprint_palmvein_lightcnn/train.py --triplet --xmodal   # 再加跨模态 triplet（阶段 6）

输出：
  checkpoints/{tag}_best.pth        验证 EER 最低的那个 epoch 的 backbone 和 FC（不进 git）
  results/history_{tag}.csv         每个 epoch 的 loss 和验证结果；epoch 0 是还没训练的预训练模型
tag 是 ce、ce_triplet 或 ce_triplet_xmodal。不碰测试集，测试在阶段 5 做。
"""
import argparse
import csv
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from metrics import evaluate
from model import PalmNet, cross_modal_triplet, make_optimizer, same_modality_triplet
from palm_data import HERE, PalmDataset, PKSampler, load_split, tongji_samples

SEED = 0
EPOCHS = 30
LR_STEP = 10          # 每 10 个 epoch 学习率乘 0.1
P, K = 16, 4          # 每个 batch 16 只手掌 × (2 PP + 2 PV) = 64 张
MARGIN = 0.3
LAMBDA = 1.0          # 同模态 triplet 的权重
LAMBDA_X = 1.0        # 跨模态 triplet 的权重

CKPT_DIR = HERE / "checkpoints"
RESULTS_DIR = HERE / "results"


def val_row(backbone, val_palms, device):
    r = evaluate(backbone, val_palms, device)
    return {
        "val_eer_pp": r["PP"]["eer"], "val_eer_pv": r["PV"]["eer"],
        "val_eer_mean": (r["PP"]["eer"] + r["PV"]["eer"]) / 2,      # 挑 checkpoint 的标准
        "val_rank1_pp": r["PP"]["cmc"][0], "val_rank1_pv": r["PV"]["cmc"][0],
        "val_eer_cross": r["PP-PV"]["eer"], "val_rank1_cross": r["PP-PV"]["cmc"][0],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--triplet", action="store_true", help="加同模态 triplet loss")
    ap.add_argument("--xmodal", action="store_true", help="加跨模态 triplet loss（PP↔PV）")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--max-batches", type=int, default=None, help="每个 epoch 只跑这么多 batch（试运行用）")
    args = ap.parse_args()
    tag = "ce" + ("_triplet" if args.triplet else "") + ("_xmodal" if args.xmodal else "")

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda"

    train_palms, val_palms = load_split("train"), load_split("val")
    labels = {p: i for i, p in enumerate(train_palms)}               # 手掌号 → 0..419
    train_samples = tongji_samples(train_palms)
    loader = DataLoader(PalmDataset(train_samples, labels=labels, train=True),
                        batch_sampler=PKSampler(train_samples, P=P, K=K, seed=SEED),
                        num_workers=4, persistent_workers=True)

    model = PalmNet(len(train_palms)).to(device)
    opt = make_optimizer(model)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=LR_STEP, gamma=0.1)

    CKPT_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    log_path = RESULTS_DIR / f"history_{tag}.csv"
    fields = ["epoch", "lr", "ce", "triplet", "xmodal", "loss", "val_eer_pp", "val_eer_pv", "val_eer_mean",
              "val_rank1_pp", "val_rank1_pv", "val_eer_cross", "val_rank1_cross", "seconds"]
    with open(log_path, "w", newline="") as f:
        csv.DictWriter(f, fields).writeheader()

    def log(row):
        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fields).writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in row.items()})
        print(f"[{tag}] epoch {row['epoch']:2d}  loss {row['loss']:.4f} (CE {row['ce']:.4f}, tri {row['triplet']:.4f}, x {row['xmodal']:.4f})  "
              f"val EER PP {row['val_eer_pp']:.2%} PV {row['val_eer_pv']:.2%}  "
              f"rank-1 PP {row['val_rank1_pp']:.2%} PV {row['val_rank1_pv']:.2%}  "
              f"cross EER {row['val_eer_cross']:.2%}  {row['seconds']:.0f}s", flush=True)

    # epoch 0：还没训练的预训练模型，作为起点
    log({"epoch": 0, "lr": 0.0, "ce": float("nan"), "triplet": float("nan"), "xmodal": float("nan"), "loss": float("nan"),
         **val_row(model.backbone, val_palms, device), "seconds": 0.0})

    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        sums, n = np.zeros(4), 0
        for b, (x, y, m) in enumerate(loader):
            if args.max_batches and b >= args.max_batches:
                break
            x, y, m = x.to(device), y.to(device), m.to(device)
            emb, logits = model(x)
            ce = F.cross_entropy(logits, y)
            tri = same_modality_triplet(emb, y, m, MARGIN)        # 基线也算出来记录，但不参与训练
            xm = cross_modal_triplet(emb, y, m, MARGIN)          # 同样：没加 --xmodal 时只记录
            loss = ce + (LAMBDA * tri if args.triplet else 0) + (LAMBDA_X * xm if args.xmodal else 0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sums += [ce.item(), tri.item(), xm.item(), loss.item()]
            n += 1
        lr = opt.param_groups[0]["lr"]
        sched.step()

        row = {"epoch": epoch, "lr": lr, "ce": sums[0] / n, "triplet": sums[1] / n, "xmodal": sums[2] / n, "loss": sums[3] / n,
               **val_row(model.backbone, val_palms, device), "seconds": time.time() - t0}
        log(row)
        if row["val_eer_mean"] < best:
            best = row["val_eer_mean"]
            torch.save({"backbone": model.backbone.state_dict(), "fc": model.fc.state_dict(),
                        "epoch": epoch, "val": row, "tag": tag}, CKPT_DIR / f"{tag}_best.pth")
            print(f"[{tag}]   ↑ 验证 EER 新低 {best:.2%}，已保存", flush=True)

    print(f"[{tag}] 完成。最好的验证平均 EER {best:.2%}，记录在 {log_path}")


if __name__ == "__main__":
    main()
