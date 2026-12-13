# Palmprint and palm-vein recognition with LightCNN

Task from Dr Ng Tiong Sik (13 November 2026): fine-tune the pretrained LightCNN-29 from
[FaceX-Zoo](https://github.com/JDAI-CV/FaceX-Zoo) on palmprint (PP) and palm-vein (PV) images,
and compare training losses under identification and verification protocols, for palmprint,
palm vein and cross-modal palmprint-to-palm-vein matching.

Test set (120 palms never used for training or model selection). ID is rank-1 identification
(1200 session-2 probes against a session-1 gallery); Ver is the equal error rate over all pairs
(22,800 genuine and 2,856,000 impostor pairs per modality).

| Model | ID: PP-PP | ID: PV-PV | Ver: PP-PP (EER) | Ver: PV-PV (EER) |
| --- | --- | --- | --- | --- |
| LightCNN, pretrained only (reference) | 87.75% | 79.25% | 6.32% | 15.20% |
| LightCNN (cross-entropy) | 99.08% | 98.00% | 1.17% | 1.35% |
| LightCNN (cross-entropy + triplet) | 98.58% | **99.50%** | **1.12%** | **1.02%** |

Cross-modal PP-PV matching (palmprint gallery, palm-vein probe; 48,000 genuine and 5,712,000
impostor pairs) is included as well. The third model adds a cross-modal batch-hard triplet loss
on top of CE + same-modality triplet: the anchor is a palmprint, the positive the farthest palm vein
of the same palm and the negative the closest palm vein of another palm, plus the same with the
roles of PP and PV swapped (`L = L_ce + L_tri,same + L_tri,cross`, margin 0.3, weights 1).

| Model | ID: PP-PV | Ver: PP-PV (EER) |
| --- | --- | --- |
| LightCNN, pretrained only (reference) | 8.33% | 34.18% |
| LightCNN (cross-entropy) | 76.50% | 5.23% |
| LightCNN (cross-entropy + same-modality triplet) | **78.33%** | **4.90%** |
| LightCNN (cross-entropy + same-modality + cross-modal triplet) | 77.67% | 5.42% |

The third model on the same-modality protocols: ID PP-PP 98.75%, ID PV-PV 98.42%, Ver PP-PP EER 1.29%,
Ver PV-PV EER 1.43%.

TAR at FAR = 0.1%, with a 95% interval from 1000 bootstrap resamples of the 120 test palms:

| Model | PP-PP | PV-PV | PP-PV |
| --- | --- | --- | --- |
| LightCNN (cross-entropy) | 94.90% [92.86, 96.71] | 94.64% [92.36, 96.51] | 62.21% [56.55, 67.51] |
| LightCNN (cross-entropy + triplet) | 95.82% [93.60, 97.64] | 96.68% [95.00, 98.16] | 62.79% [56.06, 69.08] |
| LightCNN (+ cross-modal triplet) | 94.67% [92.22, 96.65] | 95.20% [92.97, 97.02] | 62.70% [56.15, 68.87] |

Fine-tuning gives most of the gain: the PV-PV EER falls from 15.20% to about 1%. Adding the triplet
loss changes the test numbers much less than it did on the validation set. A paired bootstrap over
test palms (`bootstrap_ci.py`, `results/test_bootstrap.csv`) gives the following difference,
CE + triplet minus CE, with its 95% interval:

- PV-PV TAR at FAR = 0.1%: +2.04 points [+0.79, +3.46]. This is the only one of the nine
  comparisons whose interval excludes zero.
- PV-PV EER: −0.33 points [−0.77, +0.16].
- PP-PP EER: −0.04 points [−0.38, +0.29].

The ROC curves show the same pattern: the triplet model is ahead mainly at low FAR. Each model was
trained once, so the intervals cover the choice of test palms but not training randomness.

**The cross-modal triplet loss did not improve cross-modal matching on unseen palms.** It lowered
the validation PP-PV EER from 6.31% to 5.06%, but on the test palms the PP-PV EER moved from 4.90%
to 5.42% (difference +0.52 points [−0.30, +1.37]). It also made PV-PV slightly but measurably worse:
EER +0.41 points [+0.11, +0.73], TAR at FAR = 0.1% −1.48 [−2.98, −0.19].

`diagnose_xmodal.py` compares training palms with test palms:

| Model | PP-PV EER, train palms | PP-PV EER, test palms | same-palm PP-PV cosine, train | same-palm PP-PV cosine, test |
| --- | --- | --- | --- | --- |
| CE | 0.30% | 5.23% | 0.649 | 0.467 |
| CE + triplet | 0.63% | 4.90% | 0.603 | 0.462 |
| + cross-modal triplet | 0.01% | 5.42% | 0.762 | 0.485 |

On the 420 training palms the new loss does pull each palm's PP and PV together (cosine 0.60 → 0.76).
On new palms it barely changes (0.46 → 0.49). The model memorises which palm vein belongs to
which palmprint for the training identities rather than learning a mapping that transfers. Even
CE alone shows a gap of about 5 points between training and test palms on PP-PV (0.30% vs 5.23%),
against about 1 point on PP-PP (0.09% vs 1.17%) and PV-PV (0.21% vs 1.35%). The t-SNE plot ([figures/tsne.png](figures/tsne.png)) shows the same
thing for 8 test palms. In all three fine-tuned models, most palms' PP and PV images form two
neighbouring clusters rather than one mixed cluster.

The validation set was misleading for the same reason as in the same-modality comparison: 60
palms is small. The validation gap held at every epoch, but every epoch was scored on the same
60 palms.

Figures: [CMC](figures/test_cmc.png), [ROC](figures/test_roc.png),
[score distributions](figures/test_scores.png), [training curves](figures/train_curves.png),
[t-SNE](figures/tsne.png).

## Data

The Tongji contactless palmprint and palm-vein ROIs from the dataset package Dr Ng shared
(not in git, do not publish):

| Modality | Palms | Images per palm | Sessions | Image |
| --- | --- | --- | --- | --- |
| Palmprint (PP) | 600 | 20 | 2 × 10 | 128 × 128 grayscale |
| Palm vein (PV) | 600 | 20 | 2 × 10 | 128 × 128 grayscale |

The split is by identity (palm): 420 train, 60 validation, 120 test, fixed with seed 0 in
[splits/](splits/). Identification uses session 1 as gallery and session 2 as probe.

`check_data.py` confirms the file numbering with the pretrained LightCNN before any training:
session 1 → session 2 rank-1 over all 600 palms is 78.18% for PP and 62.03% for PV (chance is 0.17%),
and PP → PV rank-1 is 3.15% against 0.02% when the PV palm numbers are shifted by one, so the same
palm number refers to the same hand in both modalities.

## Files

| File | What it does |
| --- | --- |
| `LightCNN.py` | LightCNN model definition, copied unchanged from FaceX-Zoo |
| `pretrained.py` | loads the FaceX-Zoo LightCNN-29 weights (backbone only) and checks that every key matches |
| `palm_data.py` | file index, identity split loader and PyTorch `Dataset` (112 × 112, `(x − 127.5) / 128`, no horizontal flip) |
| `make_split.py` | writes `splits/{train,val,test}_ids.txt` |
| `check_data.py` | checks the files and the numbering with pretrained features |
| `model.py` | `PalmNet` (LightCNN + a new FC layer), batch-hard triplet losses on cosine distance (same-modality and cross-modal), optimizer |
| `overfit_test.py` | trains on two fixed P×K batches for 50 steps; both losses must reach about 0 |
| `metrics.py` | identification (CMC) and verification (EER, TAR@FAR) for PP-PP, PV-PV and PP-PV |
| `train.py` | trains one model (`--triplet` adds the same-modality triplet loss, `--xmodal` the cross-modal one) and keeps the epoch with the lowest validation EER |
| `plot_history.py` | draws `figures/train_curves.png` from the per-epoch logs |
| `evaluate.py` | evaluates the pretrained model and the kept checkpoints on the test palms, writes `results/test_metrics.csv` and the CMC, ROC and score plots |
| `bootstrap_ci.py` | 95% intervals for EER, TAR at FAR = 0.1% and rank-1 by resampling test palms, paired across models |
| `plot_tsne.py` | t-SNE of 8 test palms for every model, and mean cosine similarities over all test palms |
| `diagnose_xmodal.py` | PP-PV EER and same-palm PP-PV similarity on training palms versus test palms |

Training settings, the same for all models: SGD with momentum 0.9 and weight decay 5e-4, learning rate
0.01 for the backbone and 0.1 for the new FC layer, divided by 10 every 10 epochs, 30 epochs,
P×K batches of 16 palms × (2 PP + 2 PV), triplet margin 0.3 and weight 1, seed 0.

```bash
python 04_palmprint_palmvein_lightcnn/train.py              # cross-entropy only
python 04_palmprint_palmvein_lightcnn/train.py --triplet    # cross-entropy + same-modality triplet
python 04_palmprint_palmvein_lightcnn/train.py --triplet --xmodal   # + cross-modal triplet
python 04_palmprint_palmvein_lightcnn/evaluate.py           # test set, run once after training
python 04_palmprint_palmvein_lightcnn/bootstrap_ci.py
python 04_palmprint_palmvein_lightcnn/plot_tsne.py
python 04_palmprint_palmvein_lightcnn/diagnose_xmodal.py
```

## Checkpoints

None of the weights are stored in git.

- Pretrained LightCNN-29: `Epoch_17.pt` from the LightCNN-29 row of table 3.1 in `training_mode/README.md` of
  [FaceX-Zoo](https://github.com/JDAI-CV/FaceX-Zoo),
  saved as `checkpoints/LightCNN29_facexzoo_epoch17.pt`. Needed for training and for building the network in evaluation.
- Trained models: download from the
  [v2.0 release](https://github.com/jiachenghe847-commits/dl-intro/releases/tag/v2.0) into `checkpoints/`.

| File | Model | Kept epoch |
| --- | --- | --- |
| `ce_best.pth` | cross-entropy | 21 |
| `ce_triplet_best.pth` | cross-entropy + same-modality triplet | 16 |
| `ce_triplet_xmodal_best.pth` | cross-entropy + same-modality + cross-modal triplet | 16 |

Each file holds the backbone and FC weights, the epoch and its validation results. With them, the
pretrained file (used to build the network) and the data in place
(`data/Tongji_jpg/Tongji_jpg/`, `data/Palmvein_ROI_gray_128x128/Palmvein_ROI_gray_128x128/`),
`evaluate.py` prints the test results above without training.

## Folders

- `data/` the dataset from Dr Ng (not in git, do not publish)
- `splits/` palm IDs of the train, validation and test sets
- `results/` per-epoch training logs (`history_*.csv`, `train_log_*.txt`) and test results (`test_metrics.csv`, `test_bootstrap.csv`)
- `figures/` plots
- `checkpoints/` pretrained LightCNN weights and trained models (not in git)
- `学习记录/` study notes (Chinese)
