"""
models/pretrained_loader.py
---------------------------
Loads ImageNet-1k weights from torchvision into the project's own MobileNetV2
and SwinTransformer implementations (models/mobilenet_v2.py, models/swin_transformer.py).

Both custom encoders mirror the torchvision layer structure exactly, so weights are
mapped by explicit name translation and every tensor is shape-checked before copying.
Nothing is loaded for the FFB, decoder or heads: they are always trained from scratch.

Requires: torchvision >= 0.13 (swin_t). Weights are downloaded once to the torch cache.

Usage inside hybrid_model.py (after the two backbones are created):

    if config.get("use_pretrained", False):
        from models.pretrained_loader import load_pretrained_backbones
        load_pretrained_backbones(self.mobilenet_v2, self.swin_transformer)
"""
import torch
import torch.nn as nn


def _copy(dst: nn.Module, dst_key: str, src_sd: dict, src_key: str, stats: dict):
    """Copy one tensor if it exists on both sides and shapes agree."""
    dst_sd = dst.state_dict()
    if dst_key not in dst_sd:
        stats["missing_dst"].append(dst_key); return
    if src_key not in src_sd:
        stats["missing_src"].append(src_key); return
    if dst_sd[dst_key].shape != src_sd[src_key].shape:
        stats["shape_mismatch"].append((dst_key, tuple(dst_sd[dst_key].shape), tuple(src_sd[src_key].shape))); return
    stats["pairs"].append((dst_key, src_key))


def _apply(dst: nn.Module, src_sd: dict, pairs):
    sd = dst.state_dict()
    for dk, sk in pairs:
        sd[dk] = src_sd[sk].clone()
    dst.load_state_dict(sd, strict=True)


# --------------------------------------------------------------------------- #
# MobileNetV2
# --------------------------------------------------------------------------- #
def load_mobilenet_v2_imagenet(model: nn.Module) -> dict:
    from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
    src = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1).state_dict()
    stats = {"pairs": [], "missing_dst": [], "missing_src": [], "shape_mismatch": []}

    bn = ["weight", "bias", "running_mean", "running_var", "num_batches_tracked"]

    # features.0 : Conv-BN-ReLU6  (identical naming)
    _copy(model, "features.0.0.weight", src, "features.0.0.weight", stats)
    for p in bn:
        _copy(model, f"features.0.1.{p}", src, f"features.0.1.{p}", stats)

    # features.1 .. features.17 : InvertedResidual blocks
    for k in range(1, 18):
        block = model.features[k]
        n_layers = len(block.conv)
        if n_layers == 8:   # expand -> dw -> pw-linear
            # custom flat idx : [0 conv,1 bn,2 relu,3 dw,4 bn,5 relu,6 pw,7 bn]
            # torchvision     : conv.0.0, conv.0.1, conv.1.0, conv.1.1, conv.2, conv.3
            mapping = [("0", "0.0"), ("1", "0.1"), ("3", "1.0"), ("4", "1.1"), ("6", "2"), ("7", "3")]
        else:               # expand_ratio == 1 (block 1): dw -> pw-linear
            # custom flat idx : [0 dw,1 bn,2 relu,3 pw,4 bn] ; torchvision: conv.0.0, conv.0.1, conv.1, conv.2
            mapping = [("0", "0.0"), ("1", "0.1"), ("3", "1"), ("4", "2")]
        for c_idx, t_idx in mapping:
            layer = block.conv[int(c_idx)]
            if isinstance(layer, nn.Conv2d):
                _copy(model, f"features.{k}.conv.{c_idx}.weight", src, f"features.{k}.conv.{t_idx}.weight", stats)
            else:  # BatchNorm
                for p in bn:
                    _copy(model, f"features.{k}.conv.{c_idx}.{p}", src, f"features.{k}.conv.{t_idx}.{p}", stats)

    # features.18 : last 1x1 conv (identical naming)
    _copy(model, "features.18.0.weight", src, "features.18.0.weight", stats)
    for p in bn:
        _copy(model, f"features.18.1.{p}", src, f"features.18.1.{p}", stats)

    _apply(model, src, stats["pairs"])
    return stats


# --------------------------------------------------------------------------- #
# Swin-T (patch 4, window 7, embed 96, depths [2,2,6,2])
# --------------------------------------------------------------------------- #
def load_swin_t_imagenet(model: nn.Module) -> dict:
    from torchvision.models import swin_t, Swin_T_Weights
    src = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1).state_dict()
    stats = {"pairs": [], "missing_dst": [], "missing_src": [], "shape_mismatch": []}

    # patch embedding: torchvision features.0 = Sequential(Conv, Permute, LayerNorm)
    for p in ("weight", "bias"):
        _copy(model, f"patch_embed.proj.{p}", src, f"features.0.0.{p}", stats)
        _copy(model, f"patch_embed.norm.{p}", src, f"features.0.2.{p}", stats)

    # stages: torchvision features.1/3/5/7 ; patch merging: features.2/4/6
    tv_stage = {0: 1, 1: 3, 2: 5, 3: 7}
    tv_merge = {0: 2, 1: 4, 2: 6}
    block_map = [
        ("norm1.weight", "norm1.weight"), ("norm1.bias", "norm1.bias"),
        ("attn.qkv.weight", "attn.qkv.weight"), ("attn.qkv.bias", "attn.qkv.bias"),
        ("attn.proj.weight", "attn.proj.weight"), ("attn.proj.bias", "attn.proj.bias"),
        ("attn.relative_position_bias_table", "attn.relative_position_bias_table"),
        ("norm2.weight", "norm2.weight"), ("norm2.bias", "norm2.bias"),
        ("mlp.0.weight", "mlp.0.weight"), ("mlp.0.bias", "mlp.0.bias"),
        ("mlp.3.weight", "mlp.3.weight"), ("mlp.3.bias", "mlp.3.bias"),
    ]
    for i, stage in enumerate(model.stages):
        for j in range(len(stage)):
            for ck, tk in block_map:
                _copy(model, f"stages.{i}.{j}.{ck}", src, f"features.{tv_stage[i]}.{j}.{tk}", stats)
        if i in tv_merge:
            _copy(model, f"patch_merging_layers.{i}.reduction.weight", src, f"features.{tv_merge[i]}.reduction.weight", stats)
            for p in ("weight", "bias"):
                _copy(model, f"patch_merging_layers.{i}.norm.{p}", src, f"features.{tv_merge[i]}.norm.{p}", stats)

    for p in ("weight", "bias"):
        _copy(model, f"norm.{p}", src, f"norm.{p}", stats)

    _apply(model, src, stats["pairs"])
    return stats


def _report(name: str, model: nn.Module, stats: dict):
    n_total = len([k for k in model.state_dict().keys()
                   if not k.endswith("relative_position_index")])
    print(f"🔁 {name}: {len(stats['pairs'])}/{n_total} tensors loaded from ImageNet")
    if stats["shape_mismatch"]:
        print(f"   ⚠️ shape mismatches: {stats['shape_mismatch'][:5]}")
    if stats["missing_src"]:
        print(f"   ⚠️ not found in torchvision: {stats['missing_src'][:5]}")
    if stats["missing_dst"]:
        print(f"   ⚠️ not found in custom model: {stats['missing_dst'][:5]}")


def load_pretrained_backbones(mobilenet: nn.Module, swin: nn.Module):
    """Load ImageNet weights into both encoders and print a short report."""
    s1 = load_mobilenet_v2_imagenet(mobilenet)
    _report("MobileNetV2", mobilenet, s1)
    s2 = load_swin_t_imagenet(swin)
    _report("Swin-T", swin, s2)
    return {"mobilenet": s1, "swin": s2}


if __name__ == "__main__":
    # Stand-alone check: python -m models.pretrained_loader  (run from project root)
    from models.mobilenet_v2 import MobileNetV2
    from models.swin_transformer import SwinTransformer
    m = MobileNetV2()
    s = SwinTransformer()
    load_pretrained_backbones(m, s)
    x = torch.randn(1, 3, 224, 224)
    print([f.shape for f in m(x)])
    print([f.shape for f in s(x)])
