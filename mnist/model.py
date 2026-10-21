"""模型结构：训练（step2）和检验（step3）都从这里导入，保证两边用的是同一个网络。"""
from torch import nn


def build_model():
    return nn.Sequential(
        nn.Flatten(),  # 把 28×28 的图片拉成一长条：784 个数
        nn.Linear(784, 128),  # 第 1 层：784 个输入 → 128 个输出（每个输出都是一个 w·x + b）
        nn.ReLU(),  # 非线性函数：负数变成 0，正数不变
        nn.Linear(128, 64),  # 第 2 层：128 → 64
        nn.ReLU(),
        nn.Linear(64, 10),  # 输出层：10 个分数，分别对应数字 0～9，哪个分数最高就认为是哪个数字
    )
