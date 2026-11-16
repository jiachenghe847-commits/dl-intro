# Palmprint and palm-vein recognition with LightCNN (in progress)

Task from Dr Ng Tiong Sik (13 November 2026): fine-tune the pretrained LightCNN-29 from
[FaceX-Zoo](https://github.com/JDAI-CV/FaceX-Zoo) on palmprint (PP) and palm-vein (PV) images,
and compare two training losses under identification and verification protocols.

| Model | ID: PP-PP | ID: PV-PV | Ver: PP-PP | Ver: PV-PV |
| --- | --- | --- | --- | --- |
| LightCNN (cross-entropy) | | | | |
| LightCNN (cross-entropy + triplet) | | | | |

Optional, if there is time: cross-modal PP-PV matching, with a triplet loss whose anchor is a
palmprint and whose positive is a palm vein of the same identity.

## Folders

- `data/` the dataset from Dr Ng (not in git, do not publish)
- `checkpoints/` pretrained LightCNN weights and trained models (not in git)
- `学习记录/` study notes (Chinese)
