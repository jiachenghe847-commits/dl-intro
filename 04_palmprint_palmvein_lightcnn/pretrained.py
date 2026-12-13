"""阶段 1：加载 FaceX-Zoo 预训练的 LightCNN-29，确认权重真的加载进去了

权重文件来自 FaceX-Zoo training_mode/README.md 表 3.1 里 LightCNN-29 那一行的 Google Drive 链接
（原文件名 Epoch_17.pt，在人脸数据上训练了 17 个 epoch），改名后放在 checkpoints/ 里。

.pt 里有三项：state_dict、epoch、batch_id。state_dict 的键名带前缀：
  backbone.xxx   LightCNN 本体，我们要的
  head.weight    人脸分类层，512 × 72778（72778 个人脸身份），我们不要，自己接新的 FC
所以只取 backbone. 开头的键并去掉前缀，加载后 missing 和 unexpected 必须都为空。

Usage (from the repository root):
    python 04_palmprint_palmvein_lightcnn/pretrained.py

其他脚本用法：
    from pretrained import load_lightcnn29
    backbone = load_lightcnn29()
"""
from pathlib import Path

import torch

from LightCNN import LightCNN

HERE = Path(__file__).parent
CKPT = HERE / "checkpoints" / "LightCNN29_facexzoo_epoch17.pt"

IMG_SIZE = 112      # 输入 3 × 112 × 112，经过 4 次下采样到 7 × 7
FEAT_DIM = 512      # 输出 512 维 embedding


def load_lightcnn29(ckpt_path=CKPT, verbose=False):
    """建 LightCNN-29 并加载预训练 backbone 权重。missing 或 unexpected 不为空就直接报错"""
    model = LightCNN(depth=29, drop_ratio=0.2, out_h=7, out_w=7, feat_dim=FEAT_DIM)
    # weights_only=True：只读张量和基本类型，不执行文件里的任意代码
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = {k.removeprefix("backbone."): v for k, v in ckpt["state_dict"].items()
          if k.startswith("backbone.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if verbose:
        print(f"checkpoint: {Path(ckpt_path).name}，epoch {ckpt['epoch']}")
        print(f"state_dict 共 {len(ckpt['state_dict'])} 个键，backbone 部分 {len(sd)} 个")
        print("missing:   ", missing)
        print("unexpected:", unexpected)
    if missing or unexpected:
        raise RuntimeError(f"权重没有完全对上：missing={missing}, unexpected={unexpected}")
    return model, sd


def main():
    model, sd = load_lightcnn29(verbose=True)

    # 再确认一次：模型里的参数和文件里的一模一样（不是随机初始化）
    model_sd = model.state_dict()
    same = all(torch.equal(model_sd[k], v) for k, v in sd.items())
    print("参数和文件一致:", same)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {n_params / 1e6:.2f}M")

    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, IMG_SIZE, IMG_SIZE))
    print("输入 (2, 3, 112, 112) → 输出", tuple(out.shape))
    assert same and out.shape == (2, FEAT_DIM)
    print("阶段 1 过关")


if __name__ == "__main__":
    main()
