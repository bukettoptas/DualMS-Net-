"""
eval_alpha_sensitivity.py
=========================
Inference-time sensitivity of DualMS-Net to the FFB fusion coefficient, WITHOUT retraining.

For each fold model the four learned scalar fusion weights w (alpha = sigmoid(w)) are replaced by
fixed values and the model is re-evaluated on that fold's own test images:
  learned      : as trained (reference)
  alpha=0.5    : equal weighting of the MobileNetV2 and Swin streams (w = 0)
  alpha=0.0    : MobileNetV2 features only at the fusion point (w = -20)
  alpha=1.0    : Swin features only at the fusion point   (w = +20)

Output: <run>/alpha_sensitivity.json  (per-fold and mean ± SD for Dice, IoU, HD95, accuracy, macro-F1)

Usage (project root, CPU ok, ~10-15 min):
  python eval_alpha_sensitivity.py --run ./revision_pretrained
"""
import argparse, json, os, sys
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config_manager import reset_config, get_config
from utils.dataset_loader import BUSIMammographyDataset, simple_collate_fn
from run_kfold_clean import evaluate

SETTINGS = {"learned": None, "alpha=0.5": 0.0, "alpha=0.0": -20.0, "alpha=1.0": 20.0}


def fusion_params(model):
    return [(n, p) for n, p in model.named_parameters()
            if p.numel() == 1 and ("ffb" in n.lower() or "fusion" in n.lower())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="./revision_pretrained")
    ap.add_argument("--data", default="./Dataset/BUSI-pre")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    res = json.load(open(os.path.join(args.run, "kfold_results_clean.json")))
    reset_config(); cfg = get_config()
    cfg.update(**{k: v for k, v in res["config"].items() if k in
                  ("fusion_channels", "pyramid_channels", "swin_depths", "img_size", "num_classes_clf", "num_classes_seg")})
    cfg.update(data_path=args.data, use_pretrained=False, use_augmentation=False, batch_size=args.batch, num_workers=0, pin_memory=False)
    config = cfg.as_dict()
    all_ds = BUSIMammographyDataset(data_root=args.data, split="all", config=config)
    by_name = {os.path.basename(s[0]): s for s in all_ds.samples}
    from models.hybrid_model import create_model

    out = {s: {} for s in SETTINGS}
    for k in range(5):
        ck = os.path.join(args.run, f"fold_{k}", "model_best.pth.tar")
        if not os.path.exists(ck): print(f"missing {ck}"); continue
        te = [by_name[n] for n in res["fold_assignments"][f"fold_{k}"]["test"]]
        ds = BUSIMammographyDataset(data_root=args.data, split="val", config=config, samples=te)
        loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=simple_collate_fn)
        model = create_model().to(device)
        sd = torch.load(ck, map_location=device, weights_only=False)["state_dict"]
        model.load_state_dict(sd); model.eval()
        fp = fusion_params(model)
        assert len(fp) == 4, f"expected 4 fusion weights, found {[n for n, _ in fp]}"
        learned = {n: float(torch.sigmoid(p).item()) for n, p in fp}
        print(f"fold {k}: learned alpha = {[round(v, 3) for v in learned.values()]}")
        for name, w in SETTINGS.items():
            with torch.no_grad():
                for n, p in fp:
                    p.copy_(torch.tensor(float(sd[n].item()) if w is None else w, device=device))
            r = evaluate(model, loader, device)
            out[name][f"fold_{k}"] = {
                "dice": r["segmentation_lesion_images"]["dice_mean"], "iou": r["segmentation_lesion_images"]["iou_mean"],
                "hd95": r["segmentation_lesion_images"]["hd95_mean_px"], "accuracy": r["classification"]["accuracy"],
                "f1_macro": r["classification"]["f1_macro"], "learned_alpha": learned}
            print(f"   {name:10s} dice {r['segmentation_lesion_images']['dice_mean']*100:.2f}  acc {r['classification']['accuracy']*100:.2f}")

    summary = {}
    for name, folds in out.items():
        summary[name] = {m: {"mean": float(np.mean([f[m] for f in folds.values()])), "std": float(np.std([f[m] for f in folds.values()]))}
                         for m in ("dice", "iou", "hd95", "accuracy", "f1_macro")}
    json.dump({"folds": out, "summary": summary}, open(os.path.join(args.run, "alpha_sensitivity.json"), "w"), indent=2)
    print("\n===== inference-time alpha sensitivity (mean ± SD over 5 folds) =====")
    for name, s in summary.items():
        print(f"{name:10s} Dice {s['dice']['mean']*100:.2f} ± {s['dice']['std']*100:.2f} | IoU {s['iou']['mean']*100:.2f} | "
              f"HD95 {s['hd95']['mean']:.1f} | Acc {s['accuracy']['mean']*100:.2f} ± {s['accuracy']['std']*100:.2f} | F1 {s['f1_macro']['mean']*100:.2f}")
    print("Saved:", os.path.join(args.run, "alpha_sensitivity.json"))


if __name__ == "__main__":
    main()
