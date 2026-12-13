"""阶段 3 过关测试：取 2 个固定的 batch 反复训练 50 步，两种 loss 都应该降到接近 0

能把两个 batch 背下来，说明模型、loss、反向传播、优化器这条链路是通的。
降不下去就是代码有错，先别上完整数据。
不做数据增强（要背的是固定的图），也不碰验证集和测试集。

Usage (from the repository root):
    python 04_palmprint_palmvein_lightcnn/overfit_test.py
"""
import torch
import torch.nn.functional as F

from model import PalmNet, make_optimizer, same_modality_triplet
from palm_data import PalmDataset, PKSampler, load_split, tongji_samples

STEPS = 50
LAMBDA = 1.0
MARGIN = 0.3


def get_two_batches(train_palms, labels):
    samples = tongji_samples(train_palms)
    sampler = PKSampler(samples, P=16, K=4, seed=0)
    dataset = PalmDataset(samples, labels=labels, train=False)
    batches = []
    for idx in list(sampler)[:2]:
        xs, ys, ms = zip(*(dataset[i] for i in idx))
        batches.append((torch.stack(xs), torch.tensor(ys), torch.tensor(ms)))
    return batches


def run(use_triplet, batches, num_ids, device):
    torch.manual_seed(0)
    model = PalmNet(num_ids).to(device).train()
    opt = make_optimizer(model)
    name = "CE + triplet" if use_triplet else "CE"
    print(f"\n== {name}")
    for step in range(1, STEPS + 1):
        x, y, m = (t.to(device) for t in batches[step % 2])
        emb, logits = model(x)
        ce = F.cross_entropy(logits, y)
        tri = same_modality_triplet(emb, y, m, MARGIN)
        loss = ce + LAMBDA * tri if use_triplet else ce
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (1, 2, 5, 10, 20, 30, 40, 50):
            acc = (logits.argmax(1) == y).float().mean()
            print(f"step {step:2d}  CE {ce.item():.4f}  triplet {tri.item():.4f}  batch acc {acc:.0%}")
    return ce.item(), tri.item()


def main():
    train_palms = load_split("train")
    labels = {p: i for i, p in enumerate(train_palms)}     # 手掌号 → 0..419
    batches = get_two_batches(train_palms, labels)
    x, y, m = batches[0]
    print(f"batch: x {tuple(x.shape)}，{len(set(y.tolist()))} 只手掌，PP {int((m == 0).sum())} 张 PV {int((m == 1).sum())} 张，"
          f"x 范围 {x.min():.2f} 到 {x.max():.2f}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ce_only = run(False, batches, len(train_palms), device)
    both = run(True, batches, len(train_palms), device)
    print(f"\n最后一步  CE 组：CE {ce_only[0]:.4f}（triplet 只记录不训练 {ce_only[1]:.4f}）"
          f"  CE+triplet 组：CE {both[0]:.4f}  triplet {both[1]:.4f}")


if __name__ == "__main__":
    main()
