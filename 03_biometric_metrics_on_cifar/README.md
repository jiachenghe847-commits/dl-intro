# Biometric evaluation on ResNet-18 features

Identification (1:N) and verification (1:1) protocols, applied to the features of the ResNet-18 fine-tuned on CIFAR-10. The classification layer is removed, so each image becomes a 512-dimensional L2-normalized vector, and images are compared by cosine similarity.

CIFAR classes stand in for identities. A class is not a real identity (two planes can look very different), so these numbers practise the evaluation protocols and cannot be compared with those of a real biometric system.

## Results

Main model: `best_224.pth`. Values are means over 10 random seeds. The standard deviation only reflects which images were sampled, because the model was trained once.

| Identification, 10 images per class enrolled | Rank-1 | Rank-5 | Rank-10 |
| --- | --- | --- | --- |
| CIFAR-10, 10 identities | 94.07% | 99.93% | 100% |
| CIFAR-100, 100 identities not used in fine-tuning | 49.56% | 80.79% | 89.62% |
| CIFAR-100, 10 random identities (100 draws) | 82.56% | 99.09% | 100% |

The classifier's test accuracy on CIFAR-10 is 94.56%.

| Verification | CIFAR-10 | CIFAR-100 |
| --- | --- | --- |
| EER, image vs image | 7.29% | 20.63% |
| GAR at FAR = 1%, image vs image | 65.60% | 24.00% |
| GAR at FAR = 0.1%, image vs image | 31.91% | 6.93% |
| EER, probe vs 10-image template | 2.80% | 11.08% |

Most of the CIFAR-100 performance comes from ImageNet pre-training: without fine-tuning, rank-1 is already 45.40% (CIFAR-10: 69.62%). ImageNet also contains some similar categories (for example pickup, wardrobe and tiger), so the CIFAR-100 classes are unseen only with respect to fine-tuning.

The results of the 32×32 model are in `results/`.

## Figures

| File | Content |
| --- | --- |
| `cmc_cifar10_224.png` | CIFAR-10 CMC with 1, 5, 10 and 50 enrolled images per class |
| `cmc_cifar100_224.png` | CIFAR-100 CMC compared with CIFAR-10 |
| `score_dist_224.png` | Genuine and impostor score distributions (seed 0) |
| `far_frr_224.png` | FAR and FRR against the threshold (seed 0, EER 6.95%) |
| `roc.png` | ROC curves of the two models (seed 0) |

Each figure also has a `_32` version where it applies.

## How to run

Run from the repository root, in this order. First put `best_224.pth` and `best_32.pth` into `02_cifar10_resnet18_finetune/resnet18/checkpoints/` (see the main README).

The feature files in `features/` are about 20 MB each and are not in git. The four `extract_features.py` commands regenerate them. CIFAR-100 (161 MB) downloads automatically on the first run.

| Command | What it does | Time on RTX 5060 |
| --- | --- | --- |
| `python 03_biometric_metrics_on_cifar/extract_features.py` | CIFAR-10 features, `best_224.pth` | 40 s |
| `python 03_biometric_metrics_on_cifar/extract_features.py 32` | CIFAR-10 features, `best_32.pth` | 35 s |
| `python 03_biometric_metrics_on_cifar/extract_features.py 224 cifar100` | CIFAR-100 features, `best_224.pth` | 40 s |
| `python 03_biometric_metrics_on_cifar/extract_features.py 32 cifar100` | CIFAR-100 features, `best_32.pth` | 35 s |
| `python 03_biometric_metrics_on_cifar/identification.py` | CIFAR-10 CMC (add `32` for the other model) | seconds |
| `python 03_biometric_metrics_on_cifar/verification.py` | FAR, FRR, ROC and EER for both models | 10 s |
| `python 03_biometric_metrics_on_cifar/identification_cifar100.py` | CIFAR-100 CMC, control experiment and per-class analysis for both models | 10 s |
| `python 03_biometric_metrics_on_cifar/imagenet_baseline.py` | Same protocol with ImageNet weights only | 75 s |

Figures go to `figures/` and numbers to `results/`.
