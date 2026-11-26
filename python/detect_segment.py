"""detect_segment.py - ONE frozen backbone, ONE LoRA adapter, two new heads: find every person (a box each) AND paint
their pixels, in the same forward pass. The real multi-task setup of chapter 20, with a real detection loss.

Boxes come from the person outlines of the Vision track's ten photos (read only): one box per person, around their outline.
The detection head is CenterNet-style (Zhou et al., 2019): for every cell of the 24x24 token grid it predicts how likely a
person's centre is there, the box size, and the centre's offset inside the cell.

  python detect_segment.py        # four settings, ~8 min on an M2 Max -> runs/detect_segment.json, runs/detect_segment.png
  python detect_segment.py seeds    # six settings x 3 seeds, ~45 min -> runs/detect_segment_seeds.json (resumes)
  python detect_segment.py seeds 6  # more seeds: only the missing ones run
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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # the folder above python/: the page, its templates and runs/
sys.path.insert(0, HERE)
import segment as S  # noqa: E402  (data, the mask head, the backbone)
from segment import L, M  # noqa: E402

STRIDE, H = 8, S.H                               # the hybrid's tokens are 8x8-pixel cells; crops are 192 px -> 24x24


# ----------------------------------------------------------------------------- boxes from the outlines
def boxes_for(name):
    """(N, 4) boxes x0, y0, x1, y1 in the 192-px-high photo, one per person: the box around all their polygons."""
    d = json.load(open(os.path.join(S.DATA, "outlines.json")))
    img = next(i for i in d["images"] if i["file"] == name + ".jpg")
    k = H / img["height"]
    out = []
    for p in d["people"]:
        if p["image"] == img["id"]:
            pts = np.concatenate([np.array(poly, dtype=np.float32) for poly in p["polygons"]])
            out.append([pts[:, 0].min() * k, pts[:, 1].min() * k, pts[:, 0].max() * k, pts[:, 1].max() * k])
    return torch.tensor(out)


def targets(boxes, G=H // STRIDE):
    """CenterNet targets: a Gaussian bump at each centre, plus size (log w, log h in cells) and the centre's offset."""
    heat, size, off, pos = torch.zeros(1, G, G), torch.zeros(2, G, G), torch.zeros(2, G, G), torch.zeros(1, G, G)
    ys, xs = torch.meshgrid(torch.arange(G).float(), torch.arange(G).float(), indexing="ij")
    for x0, y0, x1, y1 in boxes.tolist():
        cx, cy, w, h = (x0 + x1) / 2 / STRIDE, (y0 + y1) / 2 / STRIDE, (x1 - x0) / STRIDE, (y1 - y0) / STRIDE
        i, j = min(int(cy), G - 1), min(int(cx), G - 1)
        sx, sy = max(0.8, w / 6), max(0.8, h / 6)
        heat[0] = torch.maximum(heat[0], torch.exp(-((xs - j) ** 2 / (2 * sx ** 2) + (ys - i) ** 2 / (2 * sy ** 2))))
        heat[0, i, j] = 1.0
        size[:, i, j] = torch.tensor([np.log(max(w, 1e-3)), np.log(max(h, 1e-3))])
        off[:, i, j] = torch.tensor([cx - j, cy - i])
        pos[0, i, j] = 1.0
    return heat, size, off, pos


def batch(photos, bs, gen, dev):
    """Random 192x192 crops with their masks and the boxes whose centre falls inside; flips; brightness."""
    xs, ys, ts = [], [], []
    for _ in range(bs):
        (x, y), b = photos[int(torch.randint(len(photos), (1,), generator=gen))]
        left = int(torch.randint(x.shape[2] - H + 1, (1,), generator=gen))
        x, y = x[:, :, left:left + H], y[:, :, left:left + H]
        b = b.clone()
        b[:, [0, 2]] -= left
        c = (b[:, 0] + b[:, 2]) / 2
        b = b[(c >= 0) & (c < H)]
        b[:, [0, 2]] = b[:, [0, 2]].clamp(0, H - 1)
        if torch.rand(1, generator=gen) < 0.5:
            x, y = x.flip(-1), y.flip(-1)
            b = torch.stack([H - 1 - b[:, 2], b[:, 1], H - 1 - b[:, 0], b[:, 3]], 1) if len(b) else b
        xs.append((x * (0.8 + 0.4 * torch.rand(1, generator=gen))).clamp(0, 1))
        ys.append(y)
        ts.append(targets(b))
    tt = [torch.stack([t[k] for t in ts]).to(dev) for k in range(4)]
    return torch.stack(xs).to(dev), torch.stack(ys).to(dev), tt


# ----------------------------------------------------------------------------- the model: one backbone, two new heads
class DetHead(nn.Module):
    """New: per grid cell, 1 'a person's centre is here' score, 2 box-size numbers, 2 centre-offset numbers."""

    def __init__(self, d=256):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(d, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 5, 1))
        nn.init.constant_(self.conv[-1].bias[:1], -2.19)                 # start by predicting "no centre" (p = 0.1)

    def forward(self, grid):
        return self.conv(grid)


class DetSeg(nn.Module):
    """One backbone pass feeds both heads: boxes and a mask from the same features."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone, self.det, self.seg = backbone, DetHead(backbone.cfg.attn_width), S.SegHead(backbone.cfg.attn_width)

    def forward(self, x01):
        mean, std = torch.tensor(M.CIFAR_MEAN, device=x01.device), torch.tensor(M.CIFAR_STD, device=x01.device)
        tok = self.backbone.tokens((x01 - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1))
        B, N, D = tok.shape
        g = int(N ** 0.5)
        return self.det(tok.transpose(1, 2).reshape(B, D, g, g)), self.seg(tok, x01.shape[-2:])


def det_loss(out, heat, size, off, pos):
    """CenterNet: focal loss on the centre map, L1 on size and offset at the true centres."""
    p = torch.sigmoid(out[:, :1]).clamp(1e-4, 1 - 1e-4)
    n = pos.sum().clamp(min=1)
    focal = -((1 - p) ** 2 * torch.log(p) * pos + (1 - heat) ** 4 * p ** 2 * torch.log(1 - p) * (1 - pos)).sum() / n
    l1 = ((out[:, 1:3] - size).abs() * pos).sum() / n + ((torch.sigmoid(out[:, 3:5]) - off).abs() * pos).sum() / n
    return focal + l1


# ----------------------------------------------------------------------------- train
SETTINGS = ("frozen backbone + 2 heads", "LoRA r=16 + 2 heads", "LoRA r=16 + 2 heads + keep the old skill", "full fine-tune + 2 heads")
EXTRA = ("LoRA r=64 + 2 heads + keep the old skill", "LoRA r=16 + 2 heads + keep the old skill (weight 0.25)")   # the two remedies


def spec(setting):
    """What a setting name means: which backbone parameters train, the LoRA rank, and the distillation weight."""
    r = int(setting.split("r=")[1].split()[0]) if "r=" in setting else 0
    lam = 0.25 if "weight 0.25" in setting else (1.0 if "old skill" in setting else 0.0)
    return {"lora": setting.startswith("LoRA"), "full": setting.startswith("full"), "r": r, "lam": lam}


def train(setting, base, photos, dev, imnet=None, steps=600, bs=16, seed=0):
    torch.manual_seed(seed)
    sp = spec(setting)
    backbone = copy.deepcopy(base)
    if sp["lora"]:
        L.inject(backbone, [r"blocks\.\d+\.attn\.(q|kv|proj)", r"blocks\.\d+\.mlp\.(w_gate|w_up|w_down)"], r=sp["r"], alpha=2 * sp["r"])
    for p in backbone.parameters():
        p.requires_grad_(sp["full"] or (sp["lora"] and p.requires_grad))
    model = DetSeg(backbone).to(dev)
    heads = list(model.det.parameters()) + list(model.seg.parameters())
    back = [p for p in backbone.parameters() if p.requires_grad]
    groups = [{"params": heads, "lr": 1e-3}] + ([{"params": back, "lr": 3e-4 if setting.startswith("full") else 3e-3}] if back else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    base_lrs = [g["lr"] for g in opt.param_groups]
    distill = sp["lam"]
    if distill:
        img_iter = iter(imnet.epoch(64, torch.Generator().manual_seed(seed)))
    gen, t0 = torch.Generator().manual_seed(seed), time.time()
    for step in range(steps):
        model.train()
        if not setting.startswith("full"):
            S.freeze_bn(model)
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * M.lr_at(step, 1.0, steps // 10, steps)
        x, y, (heat, size, off, pos) = batch(photos, bs, gen, dev)
        d, s = model(x)
        loss = det_loss(d, heat, size, off, pos) + F.binary_cross_entropy_with_logits(s, y)
        if distill:                                                     # the old classifier, kept with the adapter on
            xi = imnet.normalize(next(img_iter)[0])
            with torch.no_grad():
                L.set_enabled(backbone, False)
                teacher = backbone(xi)[0]
                L.set_enabled(backbone, True)
            kd = F.kl_div(F.log_softmax(backbone(xi)[0] / 2, -1), F.log_softmax(teacher / 2, -1), log_target=True, reduction="batchmean") * 4
            loss = loss + distill * kd
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if dev.type == "mps":
        torch.mps.synchronize()
    return model, {"minutes": (time.time() - t0) / 60, "trainable_backbone": sum(p.numel() for p in back),
                   "trainable_heads": sum(p.numel() for p in heads)}


# ----------------------------------------------------------------------------- measure: boxes (AP at IoU 0.5) and masks
def box_iou(a, b):
    lt, rb = torch.maximum(a[:, None, :2], b[None, :, :2]), torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter)


@torch.no_grad()
def predict(model, x, dev, k=30):
    """The whole 192x288 photo, padded to a 288x288 square with grey (the backbone needs a square grid): one pass."""
    model.eval()
    W = x.shape[2]
    sq = torch.full((3, W, W), 0.5)
    sq[:, :H] = x
    d, s = model(sq[None].to(dev))
    heat = torch.sigmoid(d[:, :1])
    peaks = heat * (F.max_pool2d(heat, 3, 1, 1) == heat)
    sc, idx = peaks.flatten().topk(k)
    G = heat.shape[-1]
    i, j = (idx // G).float(), (idx % G).float()
    off, size = torch.sigmoid(d[0, 3:5]).flatten(1)[:, idx], d[0, 1:3].exp().flatten(1)[:, idx]
    cx, cy, w, h = (j + off[0]) * STRIDE, (i + off[1]) * STRIDE, size[0] * STRIDE, size[1] * STRIDE
    boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1).cpu()
    return boxes, sc.cpu(), (s[0, :, :H] > 0).float().cpu()


def evaluate(model, photos, dev):
    dets, n_true, inter, union, preds = [], 0, 0.0, 0.0, []
    for (x, y), gt in photos:
        boxes, scores, mask = predict(model, x, dev)
        inter += (mask * y).sum().item()
        union += ((mask + y) > 0).float().sum().item()
        used = torch.zeros(len(gt), dtype=torch.bool)
        ious = box_iou(boxes, gt) if len(gt) else torch.zeros(len(boxes), 0)
        for b in scores.argsort(descending=True).tolist():           # greedy matching, best score first
            m = ious[b].clone()
            m[used] = -1
            hit = len(gt) > 0 and m.max() >= 0.5
            if hit:
                used[m.argmax()] = True
            dets.append((scores[b].item(), bool(hit)))
        n_true += len(gt)
        preds.append((boxes[scores >= 0.3], mask))
    dets.sort(key=lambda t: -t[0])
    tp = np.cumsum([h for _, h in dets])
    prec, rec = tp / np.arange(1, len(dets) + 1), tp / n_true
    ap = sum(max([p for p, r in zip(prec, rec) if r >= t] or [0]) for t in np.linspace(0, 1, 101)) / 101   # COCO-style
    keep = [h for s_, h in dets if s_ >= 0.3]
    return {"ap50": ap, "recall_at_0.3": sum(keep) / n_true, "precision_at_0.3": sum(keep) / max(1, len(keep)),
            "mask_iou": inter / union, "people": n_true}, preds


def main():
    dev = M.pick_device()
    train_ph = [(S.load(n), boxes_for(n)) for n in S.TRAIN]
    test_ph = [(S.load(n), boxes_for(n)) for n in S.TEST]
    base = M.load_run(os.path.join(S.PLAN, "ModernHybrid/runs/modern_arch_2020_recipe"), dev)
    imnet = M.ImageData(os.path.join(S.PLAN, "ModernHybrid/data/imagenet64"), dev, dataset="imagenet64")
    acc = lambda bb: M.evaluate(bb, imnet, torch.no_grad(), limit=10000)["top1"]
    res = {"train_people": sum(len(b) for _, b in train_ph), "test_people": sum(len(b) for _, b in test_ph),
           "base_imagenet": acc(base), "runs": {}}
    pics = {}
    for setting in SETTINGS:
        model, info = train(setting, base, [((x, y), b) for (x, y), b in train_ph], dev, imnet)
        ev, pics[setting] = evaluate(model, test_ph, dev)
        info.update(ev)
        info["imagenet_on"] = acc(model.backbone)
        if L.adapters(model.backbone):
            L.set_enabled(model.backbone, False)
            info["imagenet_off"] = acc(model.backbone)
            L.set_enabled(model.backbone, True)
        res["runs"][setting] = info
        print(f"{setting:42s} AP50 {ev['ap50']:.1%}  recall {ev['recall_at_0.3']:.1%}  precision {ev['precision_at_0.3']:.1%}  "
              f"mask IoU {ev['mask_iou']:.1%}  ImageNet {info['imagenet_on']:.2%}"
              + (f" (off {info['imagenet_off']:.2%})" if "imagenet_off" in info else "") + f"  {info['minutes']:.1f} min", flush=True)
        json.dump(res, open(os.path.join(ROOT, "runs", "detect_segment.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    show = ("frozen backbone + 2 heads", "LoRA r=16 + 2 heads", "LoRA r=16 + 2 heads + keep the old skill")
    fig, ax = plt.subplots(len(test_ph), len(show) + 1, figsize=(3.1 * (len(show) + 1), 2.2 * len(test_ph)))
    for r, ((x, y), gt) in enumerate(test_ph):
        cols = [("true boxes and mask", gt, y)] + [(k, *pics[k][r]) for k in show]
        for c, (title, bxs, mk) in enumerate(cols):
            a = ax[r, c]
            a.imshow(x.permute(1, 2, 0).numpy())
            a.imshow(np.ma.masked_where(mk[0].numpy() < 0.5, mk[0].numpy()), cmap="autumn", alpha=0.35, vmin=0, vmax=1)
            for b in bxs.tolist():
                a.add_patch(mpatches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, lw=1.6, ec="#00e5ff"))
            a.axis("off")
            if r == 0:
                a.set_title(title.replace(" + 2 heads", "\n+ 2 heads").replace(" + keep", "\n+ keep"), fontsize=8)
    fig.savefig(os.path.join(ROOT, "runs", "detect_segment.png"), dpi=110, bbox_inches="tight", facecolor="white")
    print("wrote runs/detect_segment.json and runs/detect_segment.png")


def seeds(n=3):
    """Every setting with n seeds (different head start, different crops): mean and spread instead of one run."""
    dev = M.pick_device()
    train_ph = [(S.load(nm), boxes_for(nm)) for nm in S.TRAIN]
    test_ph = [(S.load(nm), boxes_for(nm)) for nm in S.TEST]
    base = M.load_run(os.path.join(S.PLAN, "ModernHybrid/runs/modern_arch_2020_recipe"), dev)
    imnet = M.ImageData(os.path.join(S.PLAN, "ModernHybrid/data/imagenet64"), dev, dataset="imagenet64")
    acc = lambda bb: M.evaluate(bb, imnet, torch.no_grad(), limit=10000)["top1"]
    path = os.path.join(ROOT, "runs", "detect_segment_seeds.json")
    res = json.load(open(path)) if os.path.exists(path) else {"seeds": n, "runs": {}}
    res["seeds"] = max(n, res.get("seeds", 0))
    for setting in SETTINGS + EXTRA:
        for seed in range(n):
            key = f"{setting} | seed {seed}"
            if key in res["runs"]:
                continue                                                # resume after an interruption
            model, info = train(setting, base, train_ph, dev, imnet, seed=seed)
            ev, _ = evaluate(model, test_ph, dev)
            info.update(ev, setting=setting, seed=seed, imagenet_on=acc(model.backbone))
            if L.adapters(model.backbone):
                L.set_enabled(model.backbone, False)
                info["imagenet_off"] = acc(model.backbone)
                L.set_enabled(model.backbone, True)
            res["runs"][key] = info
            json.dump(res, open(path, "w"), indent=1)
            print(f"{key:58s} AP50 {ev['ap50']:.1%}  mask {ev['mask_iou']:.1%}  ImageNet {info['imagenet_on']:.2%}  {info['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["seeds"]:
        seeds(int(sys.argv[2]) if len(sys.argv) > 2 else 3)     # e.g. "seeds 6": adds seeds 3-5 to the saved 0-2
    else:
        main()
