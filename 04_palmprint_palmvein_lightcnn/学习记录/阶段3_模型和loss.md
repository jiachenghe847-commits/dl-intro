# 阶段 3：模型和 loss

> 对应计划阶段 3。过关标准：CE 和 triplet 都能在一个小 batch 上让 loss 下降
> 代码：`04_palmprint_palmvein_lightcnn/model.py`、`palm_data.py` 里的 `PKSampler`、`overfit_test.py`
> 结果：✅ 两个固定 batch 训练 50 步，CE 降到 0.0007 / 0.0004，triplet 降到 0（2026-11-24）

---

## 一、做了什么

```
训练：图像 → LightCNN → 512 维 embedding ─┬→ FC（420 个训练手掌）→ 交叉熵
                                          └→ L2 归一化 → batch-hard triplet（PP、PV 各算一次，相加）
测试：图像 → LightCNN → 512 维 embedding → L2 归一化 → 比余弦相似度（FC 丢掉）
```

| 部件 | 在哪 | 作用 |
|---|---|---|
| `PalmNet` | `model.py` | 预训练 LightCNN + 新的 FC，前向返回 (embedding, logits) |
| `batch_hard_triplet` | `model.py` | 每个 anchor 找最难的 positive 和 negative，算 triplet loss |
| `same_modality_triplet` | `model.py` | PP 只和 PP 比、PV 只和 PV 比，两项相加 |
| `make_optimizer` | `model.py` | SGD，backbone 学习率 0.01，FC 学习率 0.1 |
| `PKSampler` | `palm_data.py` | 每个 batch 16 只手掌 × 4 张（2 PP + 2 PV） |
| `overfit_test.py` | | 过关测试 |

```bash
python 04_palmprint_palmvein_lightcnn/overfit_test.py
```

## 二、代码里的关键几步

### 1. P×K 采样

普通 `shuffle=True`：64 张图从 16800 张训练图里随机抽，同一只手掌在一个 batch 里出现两次的机会很小，triplet 找不到 positive，loss 就是 0，等于没训练。

`PKSampler`：先随机选 P = 16 只手掌，每只取 2 张 PP + 2 张 PV，凑成 64 张。这样每种模态里每只手掌都有 2 张，同模态 triplet 一定有 positive。

一个 epoch 把 420 只手掌过 10 遍（`repeats=10`），共 420 × 10 / 16 = 262 个 batch，每只手掌被抽 10 次 × 4 张 = 40 张，大约等于把它的图都看一遍。

### 2. batch-hard triplet

```python
emb = F.normalize(emb, dim=1)
dist = 1 - emb @ emb.T                                         # (B, B) 两两余弦距离
same = labels[:, None] == labels[None, :]                      # (B, B) 是不是同一只手掌
d_ap = dist.masked_fill(~same | eye, -1).max(dim=1).values     # 最难的 positive
d_an = dist.masked_fill(same, 9).min(dim=1).values             # 最难的 negative
loss = F.relu(d_ap - d_an + margin).mean()
```

| 一行 | 意思 |
|---|---|
| `masked_fill(~same \| eye, -1)` | 不是同一只手掌的、和自己的，都填 −1，取 max 时就不会被选中 → 剩下的同身份里**最远**的 |
| `masked_fill(same, 9)` | 同一只手掌的都填 9（余弦距离最大才 2），取 min 时不会被选中 → 别的身份里**最近**的 |
| `relu(d_ap − d_an + margin)` | 就是 Ng 老师纸上的 max(0, d(a,p) − d(a,n) + m) |

batch 里每张图都轮流当一次 anchor，所以一个 batch 有 64 个 triplet，不用自己组。

### 3. 两组学习率

| 参数 | 学习率 | 为什么 |
|---|---|---|
| backbone | 0.01 | 已经在人脸上学好了，只需要小幅调整，步子太大会把学到的东西破坏掉 |
| FC | 0.1 | 新建的，随机初始化，要从零学，可以快一点 |

## 三、结果

取训练集的 2 个固定 batch（不做数据增强），交替训练 50 步：

| step | CE 组：CE | CE 组：triplet（只记录） | CE+triplet 组：CE | CE+triplet 组：triplet |
|---|---|---|---|---|
| 1 | 5.99 | 0.288 | 5.99 | 0.288 |
| 5 | 4.73 | 0.215 | 4.92 | 0.063 |
| 10 | 3.62 | 0.213 | 2.04 | 0.002 |
| 20 | 0.053 | 0.042 | 0.006 | 0.000 |
| 50 | **0.0007** | 0.007 | **0.0004** | **0.000** |

两种 loss 都降到接近 0，batch 准确率 100%，过关。

## 四、能学到什么

**1. "先在一个小 batch 上过拟合"是调试训练代码最省时间的办法**

两个 batch 只有 128 张图，一个正常的模型几十步就能背下来。背不下来，一定是代码有错（标签错位、忘了 `zero_grad`、loss 写反、学习率不对……），不用等完整训练跑几个小时才发现。这一步通过只能说明"链路是通的"，不能说明模型好不好，那是阶段 4 的事。

**2. 第一步的 CE 应该约等于 ln(类别数)**

FC 刚建好时是随机的，对 420 个类给出的概率差不多都是 1/420，交叉熵 = −ln(1/420) = ln 420 ≈ 6.04。实际第一步是 5.99，对得上。如果第一步的 CE 远大于这个数，说明初始化或输入有问题。这是一个随手就能做的检查。

**3. 预训练特征已经有一定区分度**

第一步的 triplet loss 是 0.288，比 margin 0.3 还小。如果特征完全随机，d(a,p) 和 d(a,n) 差不多，loss 应该约等于 margin。比 margin 小说明人脸权重提出的特征里，同一只手掌已经比别的手掌更近一些了，和阶段 2 里 78% 的 rank-1 一致。

**4. 只训练 CE，triplet loss 也会跟着降**

CE 组没有训练 triplet，但 triplet 从 0.288 降到了 0.007。因为要把 420 类分开，FC 前面的 embedding 本身就得把不同手掌拉开。但它降得慢（第 10 步还是 0.213），加了 triplet 的组第 10 步已经是 0.002。CE 只要求"能被 FC 分开"，triplet 直接要求"同一只手掌的距离比别的手掌近至少 margin"，后者正是 verification 比的东西。阶段 4 要看的就是这个差别在没见过的手掌上还在不在。

**5. 两组实验只差一个 loss**

`overfit_test.py` 里两组用同一个随机种子、同一个 sampler、同样的两个 batch，所以 step 1 两组的数字完全一样。正式训练也要这样：除了 triplet，其他全部相同，最后的差别才能归到 triplet 上。

## 五、自查

- [ ] 为什么需要 P×K 采样？普通随机打乱会让 triplet loss 怎样？
- [ ] batch-hard 选的是哪个 positive、哪个 negative？`masked_fill` 里填 −1 和 9 是为什么？
- [ ] 余弦距离的范围是多少？为什么算之前要 L2 归一化？
- [ ] 为什么 backbone 和 FC 用不同的学习率？
- [ ] 第一步的 CE 应该是多少？为什么？
- [ ] 过拟合测试通过，能说明模型效果好吗？
- [ ] 只训练 CE 时，triplet loss 为什么也会降？那为什么还要加 triplet？
