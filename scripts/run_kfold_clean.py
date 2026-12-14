"""
run_kfold_clean.py
==================
Leakage-free 5-fold cross-validation for DualMS-Net (revision run).

Protocol
--------
1. Folds are built on the ORIGINAL BUSI images only (780 = 133/437/210).
   The script refuses to run if it finds an augmented folder (>1000 images).
2. Augmentation is on-the-fly (utils/medical_transforms.py) and is applied
   ONLY to the training subset of each fold. Validation and test subsets use
   NoTransforms (resize + normalize).
3. Within each outer fold, 10% of the training images are held out as an
   INNER validation set (stratified). Early stopping and best-epoch selection
   use ONLY this inner set. The outer test fold is touched exactly once, at
   the end, with the selected checkpoint.
4. Per fold we record: macro classification metrics, confusion matrix,
   per-class metrics, Dice/IoU/HD95/ASSD on lesion images, false-positive
   behaviour on normal images, and (optionally) STU segmentation results
   from the same checkpoint. Fold assignments and seed are written to disk.

Usage (from the project root, same folder as experiment_runner.py):
    python run_kfold_clean.py --data ./Dataset/BUSI --out ./revision_results
    python run_kfold_clean.py --data ./Dataset/BUSI --out ./revision_results --stu ./Dataset/STU

Place this file next to experiment_runner.py so that `utils/` and `models/`
are importable.
"""

import argparse
import json
import os
import random
import time
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, ConcatDataset

from config_manager import ConfigManager, reset_config, get_config
from utils.dataset_loader import BUSIMammographyDataset, simple_collate_fn
from utils.train import MammographyTrainer
from utils.utils import calculate_distance_metrics

CLASS_NAMES = ["Normal", "Benign", "Malignant"]
SEED = 42


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loader(samples, split, config, shuffle, drop_last, repeat=1):
    ds = BUSIMammographyDataset(
        data_root=config["data_path"], split=split, config=config, samples=samples
    )
    if repeat > 1:  # each pass draws fresh random on-the-fly augmentations
        ds = ConcatDataset([ds] * repeat)
    return DataLoader(
        ds,
        batch_size=config["batch_size"],
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
        collate_fn=simple_collate_fn,
        drop_last=drop_last,
    )


def per_class_specificity(cm: np.ndarray) -> List[float]:
    spec = []
    total = cm.sum()
    for c in range(cm.shape[0]):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        tn = total - tp - fp - fn
        spec.append(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0)
    return spec


def dice_iou(pred: np.ndarray, gt: np.ndarray):
    pred = pred > 0
    gt = gt > 0
    inter = np.logical_and(pred, gt).sum()
    ps, gs = pred.sum(), gt.sum()
    dice = 2.0 * inter / (ps + gs) if (ps + gs) > 0 else 1.0
    union = np.logical_or(pred, gt).sum()
    iou = inter / union if union > 0 else 1.0
    return float(dice), float(iou)


@torch.no_grad()
def evaluate(model, loader, device, spacing=(1.0, 1.0)) -> Dict:
    """Full evaluation of one checkpoint on one loader."""
    model.eval()
    y_true, y_pred = [], []
    lesion_dice, lesion_iou, hd95s, assds = [], [], [], []
    pred_empty_on_lesion = 0
    normal_total = normal_with_fp = 0
    normal_fp_pixels = []

    for images, targets in loader:
        images = images.to(device)
        out = model(images)
        clf = out["classification"].argmax(1).cpu().numpy()
        seg = out["segmentation"].argmax(1).cpu().numpy()  # [B,H,W]
        gt_clf = targets["classification"].numpy()
        gt_seg = targets["segmentation"].numpy()

        y_true.extend(gt_clf.tolist())
        y_pred.extend(clf.tolist())

        for i in range(len(gt_clf)):
            if gt_seg[i].sum() > 0:  # lesion image (benign / malignant)
                d, j = dice_iou(seg[i], gt_seg[i])
                lesion_dice.append(d)
                lesion_iou.append(j)
                dm = calculate_distance_metrics(seg[i], gt_seg[i], spacing)
                if dm["status"] == "success":
                    hd95s.append(dm["hausdorff_95"])
                    assds.append(dm["average_surface_distance"])
                else:
                    pred_empty_on_lesion += 1
            else:  # normal image: any predicted lesion pixel is a false positive
                normal_total += 1
                fp = int((seg[i] > 0).sum())
                normal_fp_pixels.append(fp)
                if fp > 0:
                    normal_with_fp += 1

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    res = {
        "classification": {
            "n_images": len(y_true),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "specificity_macro": float(np.mean(per_class_specificity(cm))),
            "precision_per_class": precision_score(y_true, y_pred, average=None, zero_division=0).tolist(),
            "recall_per_class": recall_score(y_true, y_pred, average=None, zero_division=0).tolist(),
            "f1_per_class": f1_score(y_true, y_pred, average=None, zero_division=0).tolist(),
            "specificity_per_class": per_class_specificity(cm),
            "confusion_matrix": cm.tolist(),
            "class_names": CLASS_NAMES,
        },
        "segmentation_lesion_images": {
            "n_images": len(lesion_dice),
            "dice_mean": float(np.mean(lesion_dice)) if lesion_dice else None,
            "dice_std_over_images": float(np.std(lesion_dice)) if lesion_dice else None,
            "iou_mean": float(np.mean(lesion_iou)) if lesion_iou else None,
            "hd95_mean_px": float(np.mean(hd95s)) if hd95s else None,
            "hd95_median_px": float(np.median(hd95s)) if hd95s else None,
            "assd_mean_px": float(np.mean(assds)) if assds else None,
            "n_images_with_empty_prediction": pred_empty_on_lesion,
            "note": "Distances in pixels at 224x224 (BUSI has no physical spacing).",
        },
        "segmentation_normal_images": {
            "n_images": normal_total,
            "n_with_any_false_positive": normal_with_fp,
            "false_positive_image_rate": float(normal_with_fp / normal_total) if normal_total else None,
            "mean_fp_pixels": float(np.mean(normal_fp_pixels)) if normal_fp_pixels else None,
            "mean_fp_area_fraction": float(np.mean(normal_fp_pixels) / (224 * 224)) if normal_fp_pixels else None,
        },
    }
    return res


def load_stu_samples(stu_root: str):
    """STU: flat folder, masks named mask_N.*, image with the same N under any other name.
    All STU images contain a lesion; the class label is a placeholder (classification is NOT evaluated)."""
    import re
    files = [f for f in os.listdir(stu_root) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]
    masks = {re.search(r"(\d+)", f).group(1): f for f in files if f.lower().startswith("mask")}
    images = {}
    for f in files:
        if f.lower().startswith("mask"):
            continue
        m = re.search(r"(\d+)", f)
        if m:
            images[m.group(1)] = f
    samples = []
    for n, mf in sorted(masks.items(), key=lambda x: int(x[0])):
        if n in images:
            samples.append((os.path.join(stu_root, images[n]), os.path.join(stu_root, mf), 2, "malignant"))
        else:
            print(f"⚠️ STU: no image for {mf}, skipped")
    print(f"STU samples: {len(samples)}")
    return samples


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./Dataset/BUSI-pre", help="folder with ORIGINAL BUSI images")
    ap.add_argument("--out", default="./revision_results")
    ap.add_argument("--stu", default="./Dataset/STU", help="optional STU root for external segmentation test")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--repeat", type=int, default=5,
                    help="how many augmented passes over the training subset per epoch")
    ap.add_argument("--freeze_alpha", action="store_true",
                    help="FFB ablation: fix the fusion weights at alpha=0.5 (w=0, not trainable)")
    ap.add_argument("--pretrained", action="store_true",
                    help="use ImageNet-pretrained MobileNetV2 / Swin weights (sets config use_pretrained)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--fusion", type=int, default=128, help="fusion/pyramid channels (128 = paper)")
    ap.add_argument("--inner_val", type=float, default=0.10)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    seed_everything(SEED)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Config (single source of truth, same as the paper except where noted) ----
    reset_config()
    cfg_mgr: ConfigManager = get_config()
    cfg_mgr.update(
        data_path=args.data,
        epochs=args.epochs,
        early_stopping_patience=args.patience,
        batch_size=args.batch,
        learning_rate=args.lr,
        fusion_channels=args.fusion,
        pyramid_channels=args.fusion,
        use_augmentation=True,         # on-the-fly, train subset only
        use_pretrained=bool(args.pretrained),
        k_folds=args.folds,
        num_workers=0,
        pin_memory=False,
    )
    base_config = cfg_mgr.as_dict()

    # ---- Load originals and sanity-check that this is NOT the augmented folder ----
    all_ds = BUSIMammographyDataset(data_root=args.data, split="all", config=base_config)
    samples = all_ds.samples
    labels = np.array([s[2] for s in samples])
    counts = {c: int((labels == i).sum()) for i, c in enumerate(CLASS_NAMES)}
    print(f"\nOriginal images found: {len(samples)}  {counts}")
    if len(samples) > 1000:
        raise SystemExit(
            "❌ This folder contains more than 1000 images. It looks like the augmented "
            "dataset. Point --data at the ORIGINAL BUSI folder (780 images)."
        )
    if len(samples) != 780:
        print("⚠️ Expected 780 BUSI images; continuing, but check the folder.")

    # ---- Inverse-frequency class weights from ORIGINAL counts ----
    n, k = len(labels), len(CLASS_NAMES)
    class_weights = [float(n / (k * (labels == i).sum())) for i in range(k)]
    cfg_mgr.update(use_class_weights=True, class_weights=class_weights)
    print(f"Class weights (inverse frequency): {np.round(class_weights, 4).tolist()}")

    # ---- Outer stratified folds on ORIGINAL images ----
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
    splits = list(skf.split(np.zeros(len(samples)), labels))

    fold_assignments, fold_results = {}, {}
    resume_path = os.path.join(args.out, "kfold_results_clean.json")
    if os.path.exists(resume_path):
        prev = json.load(open(resume_path))
        fold_results = prev.get("folds", {})
        fold_assignments = prev.get("fold_assignments", {})
        print(f"RESUME: found {len(fold_results)} completed fold(s) in {resume_path}: {sorted(fold_results)}")
    stu_samples = load_stu_samples(args.stu) if args.stu else None
    t0 = time.time()

    for fold, (trainval_idx, test_idx) in enumerate(splits):
        if f"fold_{fold}" in fold_results:
            print(f"FOLD {fold+1}/{args.folds}: already completed, skipping"); continue
        print(f"\n{'='*70}\nFOLD {fold+1}/{args.folds}\n{'='*70}")

        # Inner stratified validation split (model selection / early stopping only)
        tr_idx, va_idx = train_test_split(
            trainval_idx,
            test_size=args.inner_val,
            stratify=labels[trainval_idx],
            random_state=SEED + fold,
        )
        fold_assignments[f"fold_{fold}"] = {
            "train": [os.path.basename(samples[i][0]) for i in tr_idx],
            "inner_val": [os.path.basename(samples[i][0]) for i in va_idx],
            "test": [os.path.basename(samples[i][0]) for i in test_idx],
        }
        print(f"train {len(tr_idx)} (x{args.repeat} augmented passes/epoch) | inner-val {len(va_idx)} | test {len(test_idx)}")

        fold_dir = os.path.join(args.out, f"fold_{fold}")
        cfg_mgr.update(save_dir=fold_dir, log_dir=os.path.join(fold_dir, "logs"))
        config = cfg_mgr.as_dict()

        train_loader = make_loader([samples[i] for i in tr_idx], "train", config, True, True,
                                   repeat=args.repeat)  # augmented, repeated per epoch
        val_loader = make_loader([samples[i] for i in va_idx], "val", config, False, False)     # no aug
        test_loader = make_loader([samples[i] for i in test_idx], "val", config, False, False)  # no aug

        # Fresh model per fold (create_model reads the global config)
        from models.hybrid_model import create_model
        model = create_model().to(device)

        if args.freeze_alpha:
            frozen = []
            for n_, p_ in model.named_parameters():
                if p_.numel() == 1 and ("ffb" in n_.lower() or "fusion" in n_.lower()):
                    p_.data.zero_(); p_.requires_grad_(False); frozen.append(n_)
            print(f"FFB ablation: {len(frozen)} fusion weights frozen at alpha=sigmoid(0)=0.5 -> {frozen}")
            assert len(frozen) == 4, "expected 4 scalar fusion weights; check parameter names"

        trainer = MammographyTrainer(model, train_loader, val_loader, config)
        trainer.train()

        # Load the checkpoint selected on the INNER validation set
        ck = torch.load(os.path.join(fold_dir, "model_best.pth.tar"), map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])

        res = {
            "best_epoch": int(trainer.best_epoch + 1),
            "inner_val_best_combined_score": float(trainer.best_val_score),
            "test": evaluate(model, test_loader, device),
        }
        if stu_samples:
            stu_loader = make_loader(stu_samples, "val", config, False, False)
            res["stu_external"] = evaluate(model, stu_loader, device)["segmentation_lesion_images"]

        fold_results[f"fold_{fold}"] = res
        print(json.dumps(res["test"]["classification"], indent=1)[:600])
        print(f"Lesion Dice: {res['test']['segmentation_lesion_images']['dice_mean']:.4f} | "
              f"HD95: {res['test']['segmentation_lesion_images']['hd95_mean_px']}")

        # Save after every fold so nothing is lost if the run is interrupted
        with open(os.path.join(args.out, "kfold_results_clean.json"), "w") as f:
            json.dump({"config": config, "fold_assignments": fold_assignments,
                       "folds": fold_results}, f, indent=2)

    # ---- Aggregate: mean ± std over folds ----
    def agg(path):
        vals = []
        for r in fold_results.values():
            v = r
            for p in path:
                v = v[p] if v is not None else None
            if v is not None:
                vals.append(v)
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)), "per_fold": vals} if vals else None

    summary = {
        "accuracy": agg(["test", "classification", "accuracy"]),
        "precision_macro": agg(["test", "classification", "precision_macro"]),
        "recall_macro": agg(["test", "classification", "recall_macro"]),
        "f1_macro": agg(["test", "classification", "f1_macro"]),
        "specificity_macro": agg(["test", "classification", "specificity_macro"]),
        "dice_lesion": agg(["test", "segmentation_lesion_images", "dice_mean"]),
        "iou_lesion": agg(["test", "segmentation_lesion_images", "iou_mean"]),
        "hd95_px": agg(["test", "segmentation_lesion_images", "hd95_mean_px"]),
        "assd_px": agg(["test", "segmentation_lesion_images", "assd_mean_px"]),
        "normal_fp_image_rate": agg(["test", "segmentation_normal_images", "false_positive_image_rate"]),
        "pooled_confusion_matrix": np.sum(
            [np.array(r["test"]["classification"]["confusion_matrix"]) for r in fold_results.values()], axis=0
        ).tolist(),
    }
    if stu_samples:
        summary["stu_dice"] = agg(["stu_external", "dice_mean"])
        summary["stu_iou"] = agg(["stu_external", "iou_mean"])
        summary["stu_hd95_px"] = agg(["stu_external", "hd95_mean_px"])

    with open(os.path.join(args.out, "kfold_results_clean.json"), "w") as f:
        json.dump({"config": cfg_mgr.as_dict(), "seed": SEED,
                   "run_settings": {"repeat": args.repeat, "pretrained": bool(args.pretrained), "freeze_alpha": bool(args.freeze_alpha),
                                    "patience": args.patience, "epochs": args.epochs}, "class_counts": counts,
                   "class_weights": class_weights, "fold_assignments": fold_assignments,
                   "folds": fold_results, "summary": summary,
                   "runtime_hours": (time.time() - t0) / 3600}, f, indent=2)

    print(f"\n{'='*70}\nSUMMARY (mean ± std over {args.folds} folds)\n{'='*70}")
    for k_, v in summary.items():
        if isinstance(v, dict) and "mean" in v:
            print(f"{k_:>22}: {v['mean']:.4f} ± {v['std']:.4f}")
    print("Pooled confusion matrix (rows = true, cols = pred):", summary["pooled_confusion_matrix"])
    print(f"\nSaved: {os.path.join(args.out, 'kfold_results_clean.json')}")


if __name__ == "__main__":
    main()
