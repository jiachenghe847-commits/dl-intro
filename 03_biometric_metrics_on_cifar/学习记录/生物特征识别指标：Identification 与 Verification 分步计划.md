# 生物特征识别指标：Identification 与 Verification 分步计划

Oct 24, 2026 · @jiacheng he

## 总览

6 天内弄懂 Ng 老师布置的两类生物特征评估协议，并用已经训好的 ResNet-18 亲手实现一遍，带着代码和图去见面。这次不用写报告，但见面时要能讲清楚三件事：identification 和分类有什么不同、verification 为什么依赖阈值、两类指标分别怎么算。

| 天 | 做什么 | 过关标准 |
| --- | --- | --- |
| 1 | 概念学习 | 不看资料讲清 1:1 和 1:N 的区别、四种判定结果 |
| 2 | 提取特征向量 | 得到 10000 × 512 的特征矩阵，已做 L2 归一化 |
| 3 | Identification 实验 | 画出 CMC 曲线，算出 rank-1 和 rank-5 |
| 4 | Verification 实验 | 画出分数分布图和 ROC 曲线，算出 EER |
| 5 | 开放集扩展 | 在没训练过的 CIFAR-100 类别上画出 CMC |
| 6 | 整理和见面准备 | 代码推到 GitHub，给 Ng 老师发邮件约时间 |

**带去见面的东西**：一个新文件夹 `03_biometric_metrics_on_cifar/`（代码 + 图）、自查清单全部能答、两三个自己的问题。另外他还在看上一份的代码，见面时也要能讲清 `resnet18_finetune.py` 的每一部分。

**一个前提要先说明**：CIFAR 的类别不是真正的"身份"，每类 1000 张图差异很大，所以结果会比真实生物特征系统差得多。这次练的是评估流程，数字本身不重要。真正的生物特征数据等 Ng 老师下一步给。

## 第 1 天：概念学习

生物特征系统先把每个人的样本变成一个模板（特征向量），之后的识别和验证都只是在比较模板之间的相似度。

&#91;embedded content: identification 与 verification 的流程对比\]

左边输出一个排序，所以用 rank-k 和 CMC 评估；右边输出接受或拒绝，结果完全取决于阈值 t。

**术语**

| 术语 | 意思 |
| --- | --- |
| Enrollment（注册） | 采集一个人的样本，提取模板存进数据库 |
| Template（模板） | 模型输出的特征向量，代表这个人 |
| Gallery | 已注册的所有模板组成的库 |
| Probe | 待识别或待验证的新样本 |
| Genuine 配对 | 两个样本来自同一个人 |
| Impostor 配对 | 两个样本来自不同的人 |
| Similarity score | 两个模板的相似度，本计划用余弦相似度 |

**Identification（1:N）**：只给一个 probe，不说是谁，系统拿它和 gallery 里所有人比，按相似度从高到低排序。

- **Rank-k identification rate**：正确的人排在前 k 名之内的 probe 比例
- **CMC 曲线**：横轴 k = 1, 2, 3…，纵轴 rank-k 识别率。曲线只升不降，k 等于 gallery 人数时一定是 100%
- **Closed-set 和 open-set**：closed-set 假定 probe 一定在 gallery 里；open-set 允许 probe 是没注册过的人，系统还要能拒绝。Ng 老师说的 CMC 属于 closed-set

**Identification 和分类的区别**（Ng 老师点名要讲的）

|  | 你做过的 CIFAR-10 分类 | 生物特征 identification |
| --- | --- | --- |
| 类别 | 10 类，训练时全部见过 | 身份通常训练时没见过 |
| 最后一层 | 固定输出 10 个分数 | 去掉分类层，输出特征向量 |
| 怎么判定 | 取分数最高的类 | 和 gallery 逐个比相似度 |
| 加一个新人 | 要改输出层并重新训练 | 只要注册一个模板，不用重训 |
| 输出 | 一个标签 | 一个排序，所以能算 rank-k |
| 评估指标 | accuracy | CMC，rank-1 最接近 accuracy |

**Verification（1:1）**：probe 声称"我是 A"，系统只和 A 的模板比一次，相似度不低于阈值 t 就接受。

|  | 判为接受 | 判为拒绝 |
| --- | --- | --- |
| Genuine 配对 | Genuine Accept（正确） | False Reject（错） |
| Impostor 配对 | False Accept（错） | Genuine Reject（正确） |

Ng 老师写的 Genuine Reject 指正确拒绝冒充者，有的教材叫 True Reject。

```latex
\mathrm{FAR}(t) = \frac{\#\{\text{impostor score} \ge t\}}{\#\text{impostor}}, \qquad \mathrm{FRR}(t) = \frac{\#\{\text{genuine score} < t\}}{\#\text{genuine}}
```

- **阈值**：调高阈值，FAR 降、FRR 升；调低则反过来。银行门禁要 FAR 极低，手机解锁更在意 FRR 不能太高
- **ROC 曲线**：阈值从低扫到高，每个阈值得到一对 (FAR, GAR)，GAR = 1 − FRR，连起来就是 ROC。横轴常用对数刻度
- **EER**：FAR 和 FRR 相等时的值，一个数概括整条曲线，越低越好
- **TAR @ FAR**：比如 FAR = 0.1% 时的接受率，论文里常见

这和 Ng 老师第一次在纸上画的两个钟形曲线是同一幅图：genuine 分数一个分布，impostor 分数一个分布，阈值是中间一条竖线，两边重叠的面积就是 FAR 和 FRR。

**当天的阅读**

1. 读懂上面的内容，每个术语能用一句话说出来
2. 重读 FSB-HashNet 论文的实验部分，找出它用了哪些指标、图是怎么画的、报告了哪些数字
3. 想深入的话，ISO/IEC 19795-1 是生物特征性能测试的标准，定义了这些指标；Jain 等人的 Introduction to Biometrics 第 1 章讲得最系统

## 第 2 天：提取特征向量

把 `best_224.pth` 的分类层换成恒等映射，模型就从"输出 10 个分数"变成"输出 512 维特征向量"，这就是生物特征系统里的模板。

**步骤**

1. 在仓库里新建 `03_biometric_metrics_on_cifar/` 文件夹，写 `extract_features.py`
2. 按原来的结构建好 ResNet-18（fc 为 10 类），加载 `best_224.pth`，再把 fc 换成 `nn.Identity()`。顺序不能反，否则权重加载会因为形状不对报错
3. 测试集 10000 张图用和训练时完全一样的预处理（224×224 + ImageNet 归一化），`model.eval()` + `torch.no_grad()` 下跑一遍
4. 每个特征向量做 L2 归一化，保存特征和标签

```python
model = models.resnet18()
model.fc = nn.Linear(512, 10)
model.load_state_dict(torch.load("best_224.pth"))
model.fc = nn.Identity()          # 输出变成 512 维特征
model.eval().to(device)

feats, labels = [], []
with torch.no_grad():
    for x, y in test_loader:
        f = model(x.to(device))
        f = F.normalize(f, dim=1)  # L2 归一化
        feats.append(f.cpu()); labels.append(y)
feats = torch.cat(feats).numpy()   # (10000, 512)
labels = torch.cat(labels).numpy() # (10000,)
np.save("feats_test.npy", feats); np.save("labels_test.npy", labels)
```

**当天弄懂的概念**

- **为什么用倒数第二层**：fc 层只会把特征映射到训练时的 10 类，前面的 512 维特征才是对图像本身的描述，换一批新身份也能用
- **余弦相似度**：两个向量夹角的余弦，范围 −1 到 1。L2 归一化后，余弦相似度就等于点积，所以整个相似度矩阵就是 `S = feats @ feats.T`，一行代码
- **相似度和距离**：也可以用欧氏距离，归一化后两者是单调对应的，排序结果一样。注意距离越小越像，分数越大越像，写代码时方向别搞反

**检查**：随便取同类和不同类的几对，打印相似度。同类的平均值应该明显更高，不然说明加载或预处理有问题。

## 第 3 天：Identification 实验

把 10 个类别当成 10 个"人"，每人注册几张图做 gallery，其余图做 probe，看正确身份在排序里排第几。

**协议**

1. 固定随机种子。每类随机取 10 张做注册样本，其余 9900 张做 probe
2. 每类 10 个特征取平均，再做一次 L2 归一化，得到这个"人"的模板。gallery 就是 10 个模板
3. 每个 probe 和 10 个模板算相似度，得到 9900 × 10 的分数矩阵
4. 对每个 probe，看正确身份的分数排第几，这就是它的 rank
5. rank-k 识别率 = rank ≤ k 的 probe 比例，k 从 1 到 10，画成 CMC 曲线

**算 rank 的关键一行**：正确身份的 rank 等于"分数比它高的模板个数 + 1"。

```python
scores = probe_feats @ gallery.T                       # (9900, 10)
true_s = scores[np.arange(len(scores)), probe_labels]  # 每个 probe 正确身份的分数
ranks = (scores > true_s[:, None]).sum(axis=1) + 1
cmc = [(ranks <= k).mean() for k in range(1, 11)]
```

其余部分（划分、求平均模板、画图）自己写。

**要记录和思考的**

- rank-1 和 rank-5 各是多少。rank-1 和上次 94.56% 的分类准确率比，谁高？为什么会接近？一个用训练好的 fc 层判定，一个只靠特征之间的距离
- 只有 10 个身份，所以 k = 10 时一定是 100%，这条 CMC 曲线很短。第 5 天换成 100 个身份才更像真实场景
- **小实验**：每类注册 1 张、5 张、10 张、50 张，各画一条 CMC 放在同一张图上。注册样本越多，模板越稳定，rank-1 应该越高。真实系统里这对应"注册时采集几次指纹"

**产出**：`identification.py`、`cmc_cifar10.png`

## 第 4 天：Verification 实验

把任意两张图配成一对，同类是 genuine、不同类是 impostor，看不同阈值下系统会犯多少两种错。这一天的图最多，也是见面时最该讲透的部分。

**协议**

1. 固定随机种子，每类随机取 200 张，共 2000 张。全部 10000 张会产生约 5000 万对，没必要
2. 算 2000 × 2000 相似度矩阵，只取上三角（`np.triu_indices(n, k=1)`），避免自己和自己比、也避免同一对算两次
3. 两张图标签相同就是 genuine，否则是 impostor。应得到约 20 万个 genuine 分数、180 万个 impostor 分数

**依次画四张图**

1. **分数分布图**：genuine 和 impostor 分数各画一个直方图（`density=True`），放在同一张图上。这就是 Ng 老师纸上的两个钟形曲线，重叠越少，系统越好
2. **FAR 和 FRR 随阈值变化**：横轴阈值，两条曲线一降一升，交点就是 EER，在图上标出来
3. **ROC 曲线**：横轴 FAR（对数刻度），纵轴 GAR = 1 − FRR
4. **2×2 判定表**：选 EER 对应的阈值，统计 Genuine Accept、False Reject、False Accept、Genuine Reject 四个数，打印成表

**算 FAR 和 FRR 的技巧**：先把两组分数排序，再用二分查找数个数，扫几千个阈值也只要一瞬间。

```python
gen_s, imp_s = np.sort(gen), np.sort(imp)
th = np.linspace(-1, 1, 2001)
FRR = np.searchsorted(gen_s, th, side="left") / len(gen)      # genuine < t 的比例
FAR = 1 - np.searchsorted(imp_s, th, side="left") / len(imp)  # impostor >= t 的比例
```

**要算出的数**：EER 和对应阈值、FAR = 1% 时的 GAR、FAR = 0.1% 时的 GAR。

**对照检查**：自己算完后用 `sklearn.metrics.roc_curve(is_genuine, scores)` 再算一遍。它返回的 `fpr` 就是 FAR，`tpr` 就是 GAR，两边的 EER 应该一致。不一致就说明哪里写错了，先查 `>=` 和 `>` 的边界。

**要思考的**

- impostor 对是 genuine 对的 9 倍。为什么生物特征不用"整体准确率"，而是把 FAR 和 FRR 分开算？
- 阈值调到让 FAR = 0 时，FRR 会变成多少？这说明了什么？
- **小实验**：用 `best_32.pth` 再做一遍，比较两个模型的分数分布和 EER。上次分类准确率差 15 个点，这里差多少？

**产出**：`verification.py`、`score_dist.png`、`far_frr.png`、`roc.png`

## 第 5 天：用没见过的身份做识别

用 CIFAR-100 的 100 个类别当成 100 个模型从没见过的"新人"，不重新训练，直接用第 2 天的特征提取器做识别。这个实验最直接地回答了 Ng 老师的问题：分类器根本没法输出 CIFAR-100 的类别，但特征向量照样能用来认"人"。

**步骤**

1. 用 `torchvision.datasets.CIFAR100(train=False)` 下载测试集，100 类、每类 100 张，共 10000 张
2. 用同一个模型、同样的预处理提取特征，**不训练任何东西**
3. 每类 10 张求平均做模板，其余 90 张做 probe，共 9000 个 probe
4. 用第 3 天的代码算 CMC，k 从 1 到 100，记下 rank-1、rank-5、rank-10
5. 有余力的话，再用第 4 天的代码算这 100 类的 EER

**要思考的**

- rank-1 会比 CIFAR-10 低很多，这是正常的。原因是什么？模型只学过区分 10 类，它的特征不一定适合区分没见过的类别
- 这时 CMC 曲线的形状才有意义：rank-1 低，但 rank-10 可能高不少，说明正确答案往往排在前面，只是不在第一
- 真正的生物特征模型怎么解决这个问题？它们用大量不同身份训练，并且用专门的损失函数（比如人脸识别里常见的 ArcFace）让同一个人的特征更聚拢、不同人的更分开。这可以作为见面时的一个提问
- CIFAR-100 有些类别和 CIFAR-10 语义相近（比如 pickup truck 和 truck），这些类别的结果会不会特别好？

**产出**：`cmc_cifar100.png`，最好和第 3 天的 CMC 画在同一张图上对比

## 第 6 天：整理和见面准备

这次不交报告，见面是口头讲，所以准备的重点是图和讲解思路，而不是文字。

**整理代码**

- [ ] `03_biometric_metrics_on_cifar/` 里放 `extract_features.py`、`identification.py`、`verification.py`，加一个简短的 README，写清每个脚本做什么、怎么运行
- [ ] 所有图放进 `03_biometric_metrics_on_cifar/figures/`
- [ ] 推到 GitHub，不用发新 Release，特征文件 `.npy` 太大就不提交，README 里写怎么重新生成

**准备一段 3 分钟的讲解**，按这个顺序，每一步配一张图：

1. 怎么把分类模型改成特征提取器
2. Identification：协议、CMC 图、rank-1 和分类准确率的对比
3. 和分类的区别：用 CIFAR-100 的结果说明"没见过的身份也能认"
4. Verification：分数分布图 → FAR/FRR 曲线 → ROC → EER 处的 2×2 表
5. 两个自己的问题

**同时复习上一份的代码**。Ng 老师说还在看，见面时他可能先问 `resnet18_finetune.py`：数据怎么划分、为什么这样预处理、checkpoint 怎么选，要能对着代码讲清每一段。

**给 Ng 老师发邮件约时间**，简短即可：

```text
Dear Dr Ng,

I have studied identification and verification protocols, and implemented them on the features of my fine-tuned ResNet-18: CMC curves with rank-k identification rates, and FAR/FRR, ROC curves and EER for verification. The code is in the biometric_metrics folder of the same repository.

Would you be available to meet this week or next week? Please let me know a time that suits you.

Best regards,
He Jiacheng
```

## 概念自查

给 Ng 老师发邮件之前，每个问题都能不看资料用两三句话讲出来。

**Identification**

- [ ] 1:N 和 1:1 分别是什么？各举一个现实中的例子
- [ ] gallery 和 probe 分别是什么？
- [ ] rank-k 识别率怎么算？CMC 曲线为什么只升不降？
- [ ] identification 和普通分类有哪些不同？至少说出三点
- [ ] 为什么去掉 fc 层后，模型能识别训练时没见过的类别？
- [ ] closed-set 和 open-set 识别有什么区别？

**Verification**

- [ ] genuine 配对和 impostor 配对分别是什么？
- [ ] Genuine Accept、False Reject、False Accept、Genuine Reject 分别指什么？
- [ ] FAR 和 FRR 的分母分别是什么？
- [ ] 阈值调高或调低，FAR 和 FRR 各怎么变？
- [ ] ROC 曲线是怎么画出来的？横纵轴分别是什么？
- [ ] EER 是什么？为什么能用一个数概括整条曲线？
- [ ] 为什么不用整体准确率评估 verification？
- [ ] 分数分布图上，FAR 和 FRR 分别对应哪块面积？

**实现**

- [ ] 为什么特征要做 L2 归一化？归一化后余弦相似度等于什么？
- [ ] 你的实验里 rank-1、EER 各是多少？CIFAR-10 和 CIFAR-100 差多少，为什么？
