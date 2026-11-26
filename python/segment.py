"""segment.py - teach a trained model a NEW task with LoRA: from image classification to person segmentation.

The backbone is the hybrid from book 3 (trained to name 1,000 ImageNet classes at 64x64). The new task: paint every pixel
that belongs to a person, on the ten labelled group photos of the transformer tutorial's Vision track (read only).
The recipe is the same for any old task -> new task, e.g. detection -> segmentation:

    backbone (trained)  +  NEW head (always trained fully)  +  LoRA on the backbone (or: frozen / full fine-tune)

  python segment.py          # four settings, ~6 min on an M2 Max -> runs/segment.json and runs/segment_masks.png
  python segment.py both     # one adapter for both tasks at once (distillation), ~5 min -> adds to runs/segment.json
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # the folder above python/: the page, its templates and runs/
PLAN = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(PLAN, "ModernHybrid"))
import lora as L  # noqa: E402
import modern_hybrid as M  # noqa: E402

DATA = os.path.join(PLAN, "transformer_diagrams", "vis_data10")       # the user's labelled photos: only read
H = 192                                                               # photos scaled to 192 px high, 3:2 -> 288 wide
TRAIN, TEST = [f"people_{i}" for i in range(1, 9)], ["people_9", "people_10"]


# ----------------------------------------------------------------------------- data
def load(name):
    im = Image.open(os.path.join(DATA, name + ".jpg")).convert("RGB")
    w = round(im.width * H / im.height)
    x = torch.from_numpy(np.asarray(im.resize((w, H), Image.BILINEAR))).permute(2, 0, 1).float() / 255.0
    m = Image.open(os.path.join(DATA, name + "_mask.png")).resize((w, H), Image.NEAREST)
    y = torch.from_numpy((np.asarray(m) > 0).astype(np.float32))[None]   # person (any of them) = 1, background = 0
    return x, y


def batch(photos, bs, gen, dev):
    """Random 192x192 crops (the hybrid needs a square grid), random flips and brightness."""
    xs, ys = [], []
    for _ in range(bs):
        x, y = photos[int(torch.randint(len(photos), (1,), generator=gen))]
        left = int(torch.randint(x.shape[2] - H + 1, (1,), generator=gen))
        x, y = x[:, :, left:left + H], y[:, :, left:left + H]
        if torch.rand(1, generator=gen) < 0.5:
            x, y = x.flip(-1), y.flip(-1)
        x = (x * (0.8 + 0.4 * torch.rand(1, generator=gen))).clamp(0, 1)
        xs.append(x)
        ys.append(y)
    return torch.stack(xs).to(dev), torch.stack(ys).to(dev)


# ----------------------------------------------------------------------------- the model: backbone + a new head
class SegHead(nn.Module):
    """The new part: turns the backbone's 24x24 grid of 256-number tokens into one 'person' score per pixel.
    It is new, so it is always trained fully; LoRA only adapts weights that already exist."""

    def __init__(self, d=256):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(d, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 1, 1))

    def forward(self, tokens, size):
        B, N, D = tokens.shape
        g = int(N ** 0.5)
        grid = tokens.transpose(1, 2).reshape(B, D, g, g)              # back from a sequence to a picture
        return F.interpolate(self.conv(grid), size=size, mode="bilinear", align_corners=False)


class Segmenter(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone, self.seg = backbone, SegHead(backbone.cfg.attn_width)

    def forward(self, x01):
        mean, std = torch.tensor(M.CIFAR_MEAN, device=x01.device), torch.tensor(M.CIFAR_STD, device=x01.device)
        x = (x01 - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)       # the constants the backbone was trained with
        return self.seg(self.backbone.tokens(x), x01.shape[-2:])


def freeze_bn(model):
    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.eval()


# ----------------------------------------------------------------------------- train and measure
@torch.no_grad()
def iou(model, photos, dev):
    """Person IoU on whole photos: three overlapping square crops cover the 288-px width; their scores are averaged."""
    model.eval()
    inter = union = 0.0
    preds = []
    for x, y in photos:
        W = x.shape[2]
        score, count = torch.zeros(1, 1, H, W, device=dev), torch.zeros(1, 1, H, W, device=dev)
        for left in sorted({0, (W - H) // 2, W - H}):
            score[..., left:left + H] += model(x[None, :, :, left:left + H].to(dev))
            count[..., left:left + H] += 1
        p = (score / count > 0).float().cpu()[0]
        inter += (p * y).sum().item()
        union += ((p + y) > 0).float().sum().item()
        preds.append(p)
    return inter / union, preds


def train(setting, base, photos, dev, steps=500, bs=16, seed=0, distill=0.0, imnet=None):
    """distill > 0: every step also shows 64 ImageNet images; the model WITH the adapter must give the class scores the
    frozen original gives WITHOUT it (knowledge distillation, temperature 2). Needs no new labels."""
    torch.manual_seed(seed)
    backbone = copy.deepcopy(base) if setting != "from scratch" else M.ModernHybrid(M.HybridConfig()).to(dev)
    if setting == "LoRA r=16 + new head":
        L.inject(backbone, [r"blocks\.\d+\.attn\.(q|kv|proj)", r"blocks\.\d+\.mlp\.(w_gate|w_up|w_down)"], r=16, alpha=32)
    elif setting == "frozen backbone + new head":
        for p in backbone.parameters():
            p.requires_grad_(False)
    else:                                                               # full fine-tune, from scratch: everything trains
        for p in backbone.parameters():
            p.requires_grad_(True)
    model = Segmenter(backbone).to(dev)
    lr_back = {"LoRA r=16 + new head": 3e-3, "full fine-tune + new head": 3e-4, "from scratch": 1e-3}.get(setting, 0.0)
    groups = [{"params": list(model.seg.parameters()), "lr": 1e-3}]
    back = [p for p in backbone.parameters() if p.requires_grad]
    if back:
        groups.append({"params": back, "lr": lr_back})
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    base_lrs = [g["lr"] for g in opt.param_groups]
    gen, t0 = torch.Generator().manual_seed(seed), time.time()
    if distill:
        img_iter, T = iter(imnet.epoch(64, torch.Generator().manual_seed(seed))), 2.0
    for step in range(steps):
        model.train()
        if setting != "full fine-tune + new head" and setting != "from scratch":
            freeze_bn(model)                                            # frozen means frozen (chapter 16)
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * M.lr_at(step, 1.0, steps // 10, steps)
        x, y = batch(photos, bs, gen, dev)
        loss = F.binary_cross_entropy_with_logits(model(x), y)
        if distill:                                                     # keep the old skill with the adapter ON
            xi = imnet.normalize(next(img_iter)[0])
            with torch.no_grad():
                L.set_enabled(backbone, False)
                teacher = backbone(xi)[0]                               # the frozen original, adapter off
                L.set_enabled(backbone, True)
            student = backbone(xi)[0]                                   # the same weights, adapter on, original head
            kd = F.kl_div(F.log_softmax(student / T, -1), F.log_softmax(teacher / T, -1), log_target=True, reduction="batchmean") * T * T
            loss = loss + distill * kd
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if dev.type == "mps":
        torch.mps.synchronize()
    return model, {"minutes": (time.time() - t0) / 60, "trainable_backbone": sum(p.numel() for p in back),
                   "trainable_head": sum(p.numel() for p in model.seg.parameters()), "final_loss": loss.item()}


def both():
    """One adapter for BOTH tasks at once: segmentation + the old ImageNet skill, adapter on, one forward pass."""
    dev = M.pick_device()
    train_ph, test_ph = [load(n) for n in TRAIN], [load(n) for n in TEST]
    base = M.load_run(os.path.join(PLAN, "ModernHybrid/runs/modern_arch_2020_recipe"), dev)
    imnet = M.ImageData(os.path.join(PLAN, "ModernHybrid/data/imagenet64"), dev, dataset="imagenet64")
    res = json.load(open(os.path.join(ROOT, "runs", "segment.json")))
    res["both"] = {}
    for lam in (1.0, 4.0):
        model, info = train("LoRA r=16 + new head", base, train_ph, dev, distill=lam, imnet=imnet)
        info["test_iou"], _ = iou(model, test_ph, dev)
        info["train_iou"], _ = iou(model, train_ph, dev)
        info["imagenet_on"] = M.evaluate(model.backbone, imnet, torch.no_grad(), limit=10000)["top1"]   # original head
        L.set_enabled(model.backbone, False)
        info["imagenet_off"] = M.evaluate(model.backbone, imnet, torch.no_grad(), limit=10000)["top1"]
        L.set_enabled(model.backbone, True)
        res["both"][f"{lam:g}"] = info
        print(f"both tasks, distillation weight {lam:g}: test IoU {info['test_iou']:.1%}  ImageNet with adapter ON "
              f"{info['imagenet_on']:.2%} (off {info['imagenet_off']:.2%})  {info['minutes']:.1f} min", flush=True)
        json.dump(res, open(os.path.join(ROOT, "runs", "segment.json"), "w"), indent=1)


def main():
    dev = M.pick_device()
    train_ph, test_ph = [load(n) for n in TRAIN], [load(n) for n in TEST]
    base = M.load_run(os.path.join(PLAN, "ModernHybrid/runs/modern_arch_2020_recipe"), dev)
    orig_head = copy.deepcopy(base.head)
    imnet = M.ImageData(os.path.join(PLAN, "ModernHybrid/data/imagenet64"), dev, dataset="imagenet64")

    def imagenet(backbone):
        """The OLD skill: the same backbone with its original 1,000-class head, on 10,000 ImageNet validation images."""
        clf = copy.deepcopy(backbone)
        clf.head = orig_head
        return M.evaluate(clf, imnet, torch.no_grad(), limit=10000)["top1"]

    res = {"train": TRAIN, "test": TEST, "base_imagenet": imagenet(base), "runs": {}}
    print(f"ImageNet top-1 of the trained backbone: {res['base_imagenet']:.2%}", flush=True)
    masks = {}
    for setting in ("frozen backbone + new head", "LoRA r=16 + new head", "full fine-tune + new head", "from scratch"):
        model, info = train(setting, base, train_ph, dev)
        info["test_iou"], masks[setting] = iou(model, test_ph, dev)
        info["train_iou"], _ = iou(model, train_ph, dev)
        if setting != "from scratch":
            info["imagenet_on"] = imagenet(model.backbone)
            if L.adapters(model.backbone):
                L.set_enabled(model.backbone, False)
                info["imagenet_off"] = imagenet(model.backbone)
                L.set_enabled(model.backbone, True)
                info["adapter_kb"] = L.state_bytes(L.adapter_state(model)) / 1024
        res["runs"][setting] = info
        print(f"{setting:28s} test IoU {info['test_iou']:.1%}  train IoU {info['train_iou']:.1%}  "
              + (f"ImageNet {info['imagenet_on']:.2%}" if "imagenet_on" in info else "")
              + (f" (adapter off {info['imagenet_off']:.2%})" if "imagenet_off" in info else "")
              + f"  {info['minutes']:.1f} min", flush=True)
        json.dump(res, open(os.path.join(ROOT, "runs", "segment.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["photo", "true mask"] + list(masks)
    fig, ax = plt.subplots(len(TEST), len(cols), figsize=(2.6 * len(cols), 2.0 * len(TEST)))
    for r, (x, y) in enumerate(test_ph):
        imgs = [x.permute(1, 2, 0).numpy(), y[0].numpy()] + [masks[k][r][0].numpy() for k in masks]
        for c, (im, title) in enumerate(zip(imgs, cols)):
            ax[r, c].imshow(im, cmap=None if c == 0 else "gray", vmin=0, vmax=1)
            ax[r, c].axis("off")
            if r == 0:
                ax[r, c].set_title(title.replace(" + new head", "\n+ new head"), fontsize=8)
    fig.savefig(os.path.join(ROOT, "runs", "segment_masks.png"), dpi=110, bbox_inches="tight", facecolor="white")
    print("wrote runs/segment.json and runs/segment_masks.png")


if __name__ == "__main__":
    both() if sys.argv[1:] == ["both"] else main()
