"""
run_baselines_clean.py
======================
Trains the Table-3 baseline segmentation networks under EXACTLY the same leakage-free
protocol and the same fold assignments as DualMS-Net (run_kfold_clean.py):

  * folds read from the DualMS-Net results file (identical train / inner-val / test images)
  * on-the-fly augmentation on the training subset only, x5 passes per epoch
  * inner validation (Dice) for early stopping / checkpoint selection
  * test fold touched once; Dice / IoU / HD95 / ASSD on lesion images, FP on normal images
  * optional STU external test with every fold model

Models (from the SOTA/ folder): unet, attunet, r2unet, r2attunet (Lee et al. implementations,
random init) and deeplabv3plus (ResNet-50; --pretrained_backbone gives it ImageNet weights,
the fair counterpart to the pretrained DualMS-Net run).

Usage (project root):
  python run_baselines_clean.py --models unet attunet r2unet r2attunet deeplabv3plus \
         --folds_json ./revision_pretrained/kfold_results_clean.json --out ./revision_baselines
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config_manager import reset_config, get_config
from utils.dataset_loader import BUSIMammographyDataset, simple_collate_fn
from run_kfold_clean import evaluate, load_stu_samples, seed_everything, SEED, CLASS_NAMES


# ----------------------------------------------------------------------------- models
class SegOnly(nn.Module):
    """Wrap a 2-class segmentation net into the {classification, segmentation} interface."""
    def __init__(self, net, name):
        super().__init__(); self.net, self.name = net, name
    def forward(self, x):
        s = self.net(x)
        if isinstance(s, (tuple, list)):
            s = s[-1]
        if s.shape[-2:] != x.shape[-2:]:
            s = F.interpolate(s, size=x.shape[-2:], mode="bilinear", align_corners=False)
        if s.shape[1] == 1:                      # single-logit nets -> 2-class logits
            s = torch.cat([-s, s], dim=1)
        return {"classification": torch.zeros(x.size(0), 3, device=x.device), "segmentation": s}


def build_model(name: str, pretrained_backbone: bool) -> nn.Module:
    n = name.lower()
    if n in ("unet", "attunet", "r2unet", "r2attunet"):
        from SOTA.unetbased import U_Net, AttU_Net, R2U_Net, R2AttU_Net
        cls = {"unet": U_Net, "attunet": AttU_Net, "r2unet": R2U_Net, "r2attunet": R2AttU_Net}[n]
        net = cls(img_ch=3, output_ch=2) if n in ("unet", "attunet") else cls(img_ch=3, output_ch=2, t=2)
    elif n == "deeplabv3plus":
        from SOTA.deeplabv3plus.network.modeling import deeplabv3plus_resnet50
        net = deeplabv3plus_resnet50(num_classes=2, output_stride=16, pretrained_backbone=pretrained_backbone)
    else:
        raise ValueError(f"unknown model {name}")
    return SegOnly(net, n)


# ----------------------------------------------------------------------------- loss
class DiceCE(nn.Module):
    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target.long())
        p = torch.softmax(logits, 1)[:, 1]
        t = (target > 0).float()
        inter = (p * t).sum((1, 2)); denom = p.sum((1, 2)) + t.sum((1, 2))
        dice = 1 - ((2 * inter + 1) / (denom + 1)).mean()
        return ce + dice


# ----------------------------------------------------------------------------- data
def make_loader(samples, split, config, shuffle, drop_last, repeat=1):
    ds = BUSIMammographyDataset(data_root=config["data_path"], split=split, config=config, samples=samples)
    if repeat > 1:
        ds = ConcatDataset([ds] * repeat)
    return DataLoader(ds, batch_size=config["batch_size"], shuffle=shuffle, num_workers=0,
                      pin_memory=False, collate_fn=simple_collate_fn, drop_last=drop_last)


@torch.no_grad()
def val_dice(model, loader, device):
    model.eval(); d = []
    for images, targets in loader:
        seg = model(images.to(device))["segmentation"].argmax(1).cpu().numpy()
        gt = targets["segmentation"].numpy()
        for i in range(len(gt)):
            if gt[i].sum() == 0:
                continue
            p, g = seg[i] > 0, gt[i] > 0
            d.append(2 * np.logical_and(p, g).sum() / (p.sum() + g.sum() + 1e-8))
    return float(np.mean(d)) if d else 0.0


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["unet", "attunet", "r2unet", "r2attunet", "deeplabv3plus"])
    ap.add_argument("--folds_json", default="./revision_pretrained/kfold_results_clean.json")
    ap.add_argument("--data", default="./Dataset/BUSI-pre")
    ap.add_argument("--stu", default="./Dataset/STU")
    ap.add_argument("--out", default="./revision_baselines")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--pretrained_backbone", action="store_true", help="ImageNet ResNet-50 for DeepLabV3+")
    args = ap.parse_args()

    seed_everything(SEED)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    reset_config(); cfg = get_config()
    cfg.update(data_path=args.data, batch_size=args.batch, use_augmentation=True, num_workers=0, pin_memory=False)
    config = cfg.as_dict()

    # identical folds to the DualMS-Net run
    ref = json.load(open(args.folds_json))
    fold_assign = ref["fold_assignments"]
    all_ds = BUSIMammographyDataset(data_root=args.data, split="all", config=config)
    by_name = {os.path.basename(s[0]): s for s in all_ds.samples}
    assert len(by_name) == 780, f"expected 780 originals, found {len(by_name)}"
    stu_samples = load_stu_samples(args.stu) if args.stu and os.path.isdir(args.stu) else None

    out_path = os.path.join(args.out, "baselines_clean.json")
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}

    for name in args.models:
        results.setdefault(name, {"folds": {}})
        for fk, fa in fold_assign.items():
            if fk in results[name]["folds"]:
                print(f"skip {name} {fk} (done)"); continue
            print(f"\n{'='*70}\n{name.upper()}  {fk}\n{'='*70}")
            tr = [by_name[n] for n in fa["train"]]; va = [by_name[n] for n in fa["inner_val"]]; te = [by_name[n] for n in fa["test"]]
            tl = make_loader(tr, "train", config, True, True, repeat=args.repeat)
            vl = make_loader(va, "val", config, False, False)
            tel = make_loader(te, "val", config, False, False)

            torch.manual_seed(SEED)
            model = build_model(name, args.pretrained_backbone).to(device)
            n_params = sum(p.numel() for p in model.net.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
            scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
            crit = DiceCE()
            fold_dir = os.path.join(args.out, name, fk); os.makedirs(fold_dir, exist_ok=True)
            best, best_ep, bad, t0 = -1.0, 0, 0, time.time()

            for ep in range(args.epochs):
                model.train(); tot = 0.0
                for images, targets in tl:
                    images = images.to(device); seg_t = targets["segmentation"].to(device)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                        loss = crit(model(images)["segmentation"].float(), seg_t)
                    scaler.scale(loss).backward(); scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt); scaler.update(); tot += loss.item()
                sched.step()
                vd = val_dice(model, vl, device)
                if vd > best:
                    best, best_ep, bad = vd, ep + 1, 0
                    torch.save({"state_dict": model.state_dict(), "epoch": ep + 1, "val_dice": vd},
                               os.path.join(fold_dir, "model_best.pth"))
                else:
                    bad += 1
                print(f"[{name} {fk}] ep {ep+1:3d} loss {tot/len(tl):.4f} inner-val dice {vd:.4f} (best {best:.4f} @ {best_ep})")
                if bad >= args.patience:
                    print(f"early stop at epoch {ep+1}"); break

            model.load_state_dict(torch.load(os.path.join(fold_dir, "model_best.pth"), map_location=device)["state_dict"])
            res = evaluate(model, tel, device)
            res.pop("classification", None)                 # segmentation-only models
            fold_res = {"best_epoch": best_ep, "inner_val_best_dice": best, "params": n_params,
                        "train_hours": (time.time() - t0) / 3600, "test": res}
            if stu_samples:
                fold_res["stu_external"] = evaluate(model, make_loader(stu_samples, "val", config, False, False), device)["segmentation_lesion_images"]
            results[name]["folds"][fk] = fold_res
            print(f"TEST  dice {res['segmentation_lesion_images']['dice_mean']:.4f}  hd95 {res['segmentation_lesion_images']['hd95_mean_px']}")
            json.dump({"settings": vars(args), "results": results}, open(out_path, "w"), indent=2)

        # per-model summary
        f = results[name]["folds"]
        def agg(path):
            v = [r for r in (fr["test"] if path[0] == "test" else fr.get("stu_external") for fr in f.values()) if r]
            vals = [x[path[1]][path[2]] if path[0] == "test" else x[path[1]] for x in v]
            vals = [x for x in vals if x is not None]
            return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "per_fold": vals} if vals else None
        results[name]["summary"] = {
            "dice": agg(["test", "segmentation_lesion_images", "dice_mean"]),
            "iou": agg(["test", "segmentation_lesion_images", "iou_mean"]),
            "hd95_px": agg(["test", "segmentation_lesion_images", "hd95_mean_px"]),
            "assd_px": agg(["test", "segmentation_lesion_images", "assd_mean_px"]),
            "normal_fp_image_rate": agg(["test", "segmentation_normal_images", "false_positive_image_rate"]),
            "stu_dice": agg(["stu", "dice_mean"]) if stu_samples else None,
            "stu_hd95_px": agg(["stu", "hd95_mean_px"]) if stu_samples else None,
            "params": n_params,
        }
        json.dump({"settings": vars(args), "results": results}, open(out_path, "w"), indent=2)
        s = results[name]["summary"]
        print(f"\n>>> {name}: Dice {s['dice']['mean']:.4f} ± {s['dice']['std']:.4f} | IoU {s['iou']['mean']:.4f} | "
              f"HD95 {s['hd95_px']['mean']:.1f} | params {n_params/1e6:.2f}M")

    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
