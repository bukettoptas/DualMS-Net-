# A Multi-Task Deep Learning Architecture for Segmentation and Classification of Breast Cancer Ultrasound Images

Supplementary code and results for the manuscript
*"A Multi-Task Deep Learning Architecture for Segmentation and Classification of Breast Cancer Ultrasound Images"* (Buket Toptaş).

This repository contains the training/evaluation scripts, the exact fold assignments and the per-fold results that underlie every table in the manuscript. Model weights are not included.

## Contents

```
scripts/
  run_kfold_clean.py           leakage-free 5-fold training of DualMS-Net (BUSI), STU external test
  run_baselines_clean.py       U-Net, AttU-Net, R2U-Net, R2AttU-Net, DeepLabV3+ on the identical folds
  pretrained_loader.py         maps torchvision ImageNet weights to the MobileNetV2 / Swin-T encoders
  eval_external.py             evaluation of all trained fold models on BUS-UCLM (no fine-tuning)
  eval_alpha_sensitivity.py    inference-time sensitivity to the FFB fusion coefficient
results/
  kfold_results_imagenet.json          DualMS-Net, ImageNet-initialized encoders (final model)
  kfold_results_scratch.json           DualMS-Net, randomly initialized encoders
  kfold_results_preliminary.json       DualMS-Net, preliminary run (1 pass/epoch, patience 15)
  baseline_results.json                U-Net, AttU-Net, R2U-Net, R2AttU-Net
  baseline_deeplabv3plus_results.json  DeepLabV3+ (ImageNet-pretrained ResNet-50)
  external_results.json                all models on BUS-UCLM (683 images)
  alpha_sensitivity.json               fusion-coefficient sensitivity test
```

## Correspondence with the manuscript

| File | Manuscript |
|---|---|
| `results/kfold_results_imagenet.json` | Tables 3, 6, 9; Fig. 13; Section 4.4; fold assignments |
| `results/kfold_results_scratch.json` | Tables 3, 9 |
| `results/kfold_results_preliminary.json` | Table 9 |
| `results/baseline_results.json`, `results/baseline_deeplabv3plus_results.json` | Table 3 |
| `results/external_results.json` | Table 8 (BUS-UCLM) |
| `results/alpha_sensitivity.json` | Table 10 |

The fold assignments (test indices of the 780 BUSI images for each of the five folds, `StratifiedKFold`, seed 42) are stored under the key `fold_assignments` in `results/kfold_results_imagenet.json`; the same folds were used for all models and all runs.

## Protocol summary

- BUSI (780 original images), stratified 5-fold cross-validation at image level; 10 % of each training fold held out as inner validation set for early stopping (patience 30) and checkpoint selection.
- Augmentation on-the-fly, training subset only (h-flip 0.5, v-flip 0.1, ±5° rotation, brightness/contrast ±10 %, Gaussian noise σ = 0.02), 5 passes per epoch.
- AdamW, lr 1e-4, weight decay 1e-4, batch 8, ≤100 epochs, cosine schedule with 15-epoch warm-up.
- STU (42 images) and BUS-UCLM (683 images) used only as external test sets, without fine-tuning.

## Datasets

- BUSI: https://scholar.cu.edu.eg/?q=afahmy/pages/dataset
- STU: https://github.com/xbhlk/STU-Hospital
- BUS-UCLM: https://doi.org/10.17632/7fvgj4jsp7.3

## Running

```
python scripts/run_kfold_clean.py --data ./Dataset/BUSI-pre --stu ./Dataset/STU --out ./revision_pretrained --pretrained
python scripts/run_baselines_clean.py --folds_json ./revision_pretrained/kfold_results_clean.json --out ./revision_baselines
python scripts/run_baselines_clean.py --models deeplabv3plus --pretrained_backbone --folds_json ./revision_pretrained/kfold_results_clean.json --out ./revision_baselines_pre
python scripts/eval_external.py
python scripts/eval_alpha_sensitivity.py
```

The scripts expect the model definitions (`models/`, `SOTA/`) of the project alongside them; `pretrained_loader.py` is placed in `models/`.
