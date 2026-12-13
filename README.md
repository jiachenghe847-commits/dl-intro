# dl-intro

My first deep learning project: an MLP on MNIST, the PyTorch tutorial CNN on CIFAR-10 as a baseline, and an ImageNet-pretrained **ResNet-18 fine-tuned on CIFAR-10**. The [03_biometric_metrics_on_cifar](03_biometric_metrics_on_cifar/) folder then evaluates the ResNet-18 features with identification and verification protocols, and [04_palmprint_palmvein_lightcnn](04_palmprint_palmvein_lightcnn/) fine-tunes a face-pretrained LightCNN-29 for palmprint, palm-vein and cross-modal recognition (results in its README).

## Results

| Model | Dataset | Pretrained | Train acc | Val acc | Test acc |
| --- | --- | --- | --- | --- | --- |
| MLP (784 → 128 → 64 → 10) | MNIST | No | 98.14% | — | 97.52% |
| Tutorial CNN (baseline) | CIFAR-10 | No | — | — | 53.14% |
| ResNet-18, 32×32 input | CIFAR-10 | ImageNet | 95.13% | 80.44% | 79.54% |
| **ResNet-18, 224×224 input** | CIFAR-10 | ImageNet | 99.94% | 95.22% | **94.56%** |

ResNet-18 train and val accuracy are from the epoch whose checkpoint was kept (best validation accuracy). The baseline has no validation set; it is not seeded, so reruns vary by about 1 point (a second run gave 54.08%).

## Repository structure

The folders are numbered in the order the work was done. Each one has a `学习记录/` folder with my study notes (Chinese).

```
00_python_practice/                 Python crash course before the deep learning work
01_mnist_mlp/                       MLP on MNIST (step1 explore, step2 train, step3 evaluate)
02_cifar10_resnet18_finetune/       CIFAR-10: tutorial CNN baseline and ResNet-18 fine-tuning
  resnet18/                         ResNet-18 fine-tuning (main experiment)
    resnet18_finetune.py              train, keep the best checkpoint, test once
    evaluate_checkpoint.py            test a downloaded checkpoint without training
    plot_curves.py                    loss and accuracy curves from the per-epoch log
    results/                          history_224.csv, history_32.csv, test_result_*.txt
    figures/                          curves and confusion matrices
    checkpoints/                      put downloaded .pth files here (not in git)
  baseline_tutorial/                PyTorch tutorial "Training a Classifier" (baseline)
    cifar10_tutorial.py               tutorial code, moved to the GPU
    lr_experiment.py                  learning-rate comparison
    evaluate_confusion.py             confusion matrix of the baseline
    conv_demo.py                      convolution by hand, edge filters, learned kernels
  report/                           the report PDF sent on 21 October 2026
03_biometric_metrics_on_cifar/      identification and verification on the ResNet-18 features (see its README)
04_palmprint_palmvein_lightcnn/     palmprint and palm-vein recognition with LightCNN (see its README)
papers/                             papers I am reading
requirements.txt                    exact package versions (pip freeze)
```

## Setup

Tested on Windows 11 with an NVIDIA GeForce RTX 5060 Laptop GPU (8 GB), Python 3.11 and PyTorch 2.14.1 (CUDA 13.2 build).

```bash
conda create -n dl python=3.11
conda activate dl
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
```

RTX 50-series GPUs need a PyTorch build for CUDA 12.8 or newer. For another GPU, install PyTorch from the [selector on pytorch.org](https://pytorch.org/get-started/locally/) first, then the other packages.

## How to run

Run all commands from the repository root. Datasets download automatically on the first run (CIFAR-10 is 163 MB).

| Command | What it does | Time on RTX 5060 |
| --- | --- | --- |
| `python 02_cifar10_resnet18_finetune/resnet18/resnet18_finetune.py` | Fine-tune ResNet-18 (set `IMG_SIZE` to 224 or 32 in the file) | 17 min (224), 3 min (32) |
| `python 02_cifar10_resnet18_finetune/resnet18/plot_curves.py` | Draw loss and accuracy curves from `results/` | seconds |
| `python 02_cifar10_resnet18_finetune/resnet18/evaluate_checkpoint.py` | Test `checkpoints/best_224.pth` once (add `32` for `best_32.pth`) | 30 s |
| `python 02_cifar10_resnet18_finetune/baseline_tutorial/cifar10_tutorial.py` | Train and test the tutorial CNN baseline | 2 min |
| `python 01_mnist_mlp/step2_train.py` | Train the MNIST MLP | 30 s |

## Checkpoints

The weights are not stored in git. Download them from the [v1.0 release](https://github.com/jiachenghe847-commits/dl-intro/releases/tag/v1.0) and put each file into the `checkpoints/` folder of its project. The LightCNN palm models are in the [v2.0 release](https://github.com/jiachenghe847-commits/dl-intro/releases/tag/v2.0) (see [04_palmprint_palmvein_lightcnn](04_palmprint_palmvein_lightcnn/README.md)).

| File | Model | Folder |
| --- | --- | --- |
| `best_224.pth` | ResNet-18, 224×224, epoch 9 (**main result**) | `02_cifar10_resnet18_finetune/resnet18/checkpoints/` |
| `best_32.pth` | ResNet-18, 32×32, epoch 8 | `02_cifar10_resnet18_finetune/resnet18/checkpoints/` |
| `cifar_net.pt` | Tutorial CNN baseline | `02_cifar10_resnet18_finetune/baseline_tutorial/checkpoints/` |
| `mnist_model.pth` | MNIST MLP | `01_mnist_mlp/checkpoints/` |

With `best_224.pth` in place, `python 02_cifar10_resnet18_finetune/resnet18/evaluate_checkpoint.py` prints the 94.56% test accuracy without retraining.

## Note

Parts of the code were written with the help of an AI assistant (Claude); all experiments were run on my own machine.
