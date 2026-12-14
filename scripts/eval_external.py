"""
eval_external.py
================
Evaluates the five DualMS-Net fold models (and, if present, the five fold models of every
baseline) on an external dataset WITHOUT any training. Default: BUS-UCLM.

Step 1 (automatic): BUS-UCLM (images/ + colour-coded masks/) is converted once into a
BUSI-style folder  <out>/busuclm_busi_format/{normal,benign,malignant}/NAME.png + NAME_mask.png
  * mask colour -> class: all black = normal, green = benign, red = malignant
  * masks binarised; images converted to grey and contrast-stretched (1st-99th percentile),
    i.e. the same per-image preprocessing as onislem.m
Step 2: every fold model is run on the whole external set; classification (DualMS only) and
segmentation metrics are computed with the same `evaluate` function as the main study.

Outputs: <out>/external_results.json  (per model / per fold / summary mean ± SD)

Usage (project root, CPU is fine, ~20-40 min):
  python eval_external.py --data ./Dataset/BUS-UCLM --out ./revision_external
"""
import argparse, json, os, sys
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config_manager import reset_config, get_config
from utils.dataset_loader import BUSIMammographyDataset, simple_collate_fn
from torch.utils.data import DataLoader
from run_kfold_clean import evaluate, CLASS_NAMES

CLS_IDX = {"normal": 0, "benign": 1, "malignant": 2}


# ---------------------------------------------------------------- conversion
def convert_busuclm(src: str, dst: str):
    img_dir, msk_dir = os.path.join(src, "images"), os.path.join(src, "masks")
    if os.path.isdir(dst) and sum(len(f) for _, _, f in os.walk(dst)) > 0:
        print(f"Converted copy already exists: {dst}"); return
    for c in CLS_IDX: os.makedirs(os.path.join(dst, c), exist_ok=True)
    counts = {c: 0 for c in CLS_IDX}; unknown = []
    for f in sorted(os.listdir(img_dir)):
        if not f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")): continue
        mp = os.path.join(msk_dir, f)
        if not os.path.exists(mp): print(f"⚠️ no mask for {f}"); continue
        m = np.array(Image.open(mp).convert("RGB")).astype(int)
        r, g, b = m[..., 0], m[..., 1], m[..., 2]
        green = ((g > 100) & (r < 100) & (b < 100)).sum()
        red = ((r > 100) & (g < 100) & (b < 100)).sum()
        lesion = (m.max(-1) > 50)
        if lesion.sum() == 0: cls = "normal"
        elif green >= red: cls = "benign"
        else: cls = "malignant"
        if lesion.sum() > 0 and green == 0 and red == 0: unknown.append(f)
        img = np.array(Image.open(os.path.join(img_dir, f)).convert("L")).astype(np.float32)
        lo, hi = np.percentile(img, 1), np.percentile(img, 99)
        img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1) * 255
        base = os.path.splitext(f)[0]
        Image.fromarray(img.astype(np.uint8)).save(os.path.join(dst, cls, base + ".png"))
        Image.fromarray((lesion * 255).astype(np.uint8)).save(os.path.join(dst, cls, base + "_mask.png"))
        counts[cls] += 1
    print(f"BUS-UCLM converted: {counts}")
    if unknown: print(f"⚠️ {len(unknown)} masks with lesion but neither green nor red (treated by majority): {unknown[:5]}")
    json.dump(counts, open(os.path.join(dst, "class_counts.json"), "w"))


# ---------------------------------------------------------------- models
def load_dualms(path, device):
    from models.hybrid_model import create_model
    m = create_model().to(device)
    m.load_state_dict(torch.load(path, map_location=device, weights_only=False)["state_dict"]); m.eval()
    return m


def load_baseline(name, path, device):
    from run_baselines_clean import build_model
    m = build_model(name, False).to(device)
    m.load_state_dict(torch.load(path, map_location=device, weights_only=False)["state_dict"]); m.eval()
    return m


def agg(vals):
    vals = [v for v in vals if v is not None]
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "per_fold": vals} if vals else None


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./Dataset/BUS-UCLM")
    ap.add_argument("--name", default="BUS-UCLM")
    ap.add_argument("--out", default="./revision_external")
    ap.add_argument("--dualms", nargs="+", default=["./revision_pretrained", "./revision_scratch"],
                    help="DualMS-Net run folders (fold_k/model_best.pth.tar)")
    ap.add_argument("--baselines", nargs="+", default=["./revision_baselines", "./revision_baselines_pre"])
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    conv = os.path.join(args.out, "busuclm_busi_format")
    convert_busuclm(args.data, conv)

    reset_config(); cfg = get_config()
    cfg.update(data_path=conv, batch_size=args.batch, use_augmentation=False, use_pretrained=False, num_workers=0, pin_memory=False)
    config = cfg.as_dict()
    ds = BUSIMammographyDataset(data_root=conv, split="all", config=config)   # "all" = every image, NoTransforms
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=simple_collate_fn)
    print(f"External set {args.name}: {len(ds)} images")
    assert len(ds) > 600, f"expected all 683 BUS-UCLM images, got {len(ds)}"

    results = {"dataset": args.name, "n_images": len(ds), "models": {}}

    # ---- DualMS-Net runs
    for run in args.dualms:
        if not os.path.isdir(run): continue
        tag = "DualMS-Net " + os.path.basename(run.rstrip("/\\")).replace("revision_", "")
        folds = {}
        for k in range(5):
            p = os.path.join(run, f"fold_{k}", "model_best.pth.tar")
            if not os.path.exists(p): continue
            print(f"[{tag}] fold {k}")
            folds[f"fold_{k}"] = evaluate(load_dualms(p, device), loader, device)
        if not folds: continue
        c = [f["classification"] for f in folds.values()]; s = [f["segmentation_lesion_images"] for f in folds.values()]
        n = [f["segmentation_normal_images"] for f in folds.values()]
        results["models"][tag] = {"folds": folds, "summary": {
            "accuracy": agg([x["accuracy"] for x in c]), "f1_macro": agg([x["f1_macro"] for x in c]),
            "precision_macro": agg([x["precision_macro"] for x in c]), "recall_macro": agg([x["recall_macro"] for x in c]),
            "specificity_macro": agg([x["specificity_macro"] for x in c]),
            "recall_per_class": [agg([x["recall_per_class"][i] for x in c]) for i in range(3)],
            "pooled_confusion_matrix": np.sum([np.array(x["confusion_matrix"]) for x in c], 0).tolist(),
            "dice": agg([x["dice_mean"] for x in s]), "iou": agg([x["iou_mean"] for x in s]),
            "hd95_px": agg([x["hd95_mean_px"] for x in s]), "assd_px": agg([x["assd_mean_px"] for x in s]),
            "empty_predictions": agg([x["n_images_with_empty_prediction"] for x in s]),
            "normal_fp_image_rate": agg([x["false_positive_image_rate"] for x in n]),
            "normal_fp_area": agg([x["mean_fp_area_fraction"] for x in n])}}
        json.dump(results, open(os.path.join(args.out, "external_results.json"), "w"), indent=2)

    # ---- baselines (segmentation only)
    for root in args.baselines:
        if not os.path.isdir(root): continue
        for name in ["unet", "attunet", "r2unet", "r2attunet", "deeplabv3plus"]:
            folds = {}
            for k in range(5):
                p = os.path.join(root, name, f"fold_{k}", "model_best.pth")
                if not os.path.exists(p): continue
                print(f"[{name}] fold {k}")
                r = evaluate(load_baseline(name, p, device), loader, device); r.pop("classification", None)
                folds[f"fold_{k}"] = r
            if not folds: continue
            s = [f["segmentation_lesion_images"] for f in folds.values()]; n = [f["segmentation_normal_images"] for f in folds.values()]
            results["models"][name] = {"folds": folds, "summary": {
                "dice": agg([x["dice_mean"] for x in s]), "iou": agg([x["iou_mean"] for x in s]),
                "hd95_px": agg([x["hd95_mean_px"] for x in s]), "assd_px": agg([x["assd_mean_px"] for x in s]),
                "empty_predictions": agg([x["n_images_with_empty_prediction"] for x in s]),
                "normal_fp_image_rate": agg([x["false_positive_image_rate"] for x in n])}}
            json.dump(results, open(os.path.join(args.out, "external_results.json"), "w"), indent=2)

    print(f"\n===== {args.name}: mean ± SD over fold models =====")
    for tag, r in results["models"].items():
        s = r["summary"]; line = f"{tag:28s} Dice {s['dice']['mean']*100:.2f} ± {s['dice']['std']*100:.2f} | HD95 {s['hd95_px']['mean']:.1f}"
        if "accuracy" in s: line += f" | Acc {s['accuracy']['mean']*100:.2f} ± {s['accuracy']['std']*100:.2f} | F1 {s['f1_macro']['mean']*100:.2f}"
        print(line)
    print("Saved:", os.path.join(args.out, "external_results.json"))


if __name__ == "__main__":
    main()
