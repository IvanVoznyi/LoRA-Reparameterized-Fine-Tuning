"""lab.py - every measurement in the LoRA tutorial, on the trained models of the three earlier books.

  python lab.py hybrid    # ImageNet hybrid -> CIFAR-100 (100 new classes)            ~30 min on an M2 Max
  python lab.py vit       # CIFAR-100 ViT   -> the 20 CIFAR superclasses              ~10 min
  python lab.py llm       # TinyStories LLM -> Shakespeare                            ~10 min

Writes runs/<task>.json. Each run starts from the same trained base model and the same seed.
"""
import copy
import json
from contextlib import nullcontext
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # the folder above python/: the page, its templates and runs/
PLAN = os.path.dirname(ROOT)
for d in ("ModernHybrid", "ModernViT", "ModernTransformer"):
    sys.path.insert(0, os.path.join(PLAN, d))
import lora as L  # noqa: E402

os.makedirs(os.path.join(ROOT, "runs"), exist_ok=True)


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def freeze_bn(model):
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def train_vision(M, model, data, epochs, lr, n_classes, bn_eval=True, b_ratio=1.0, wd=0.0, seed=0):
    """Fine-tune whatever is trainable. bn_eval keeps every BatchNorm in eval mode, so a frozen backbone stays frozen."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.AdamW(L.param_groups(model, lr, wd, b_ratio))
    base = [g["lr"] for g in opt.param_groups]
    spe = len(data.y["train"]) // 256
    total, step, gen, t0 = epochs * spe, 0, torch.Generator().manual_seed(seed), time.time()
    for _ in range(epochs):
        model.train()
        if bn_eval:
            freeze_bn(model)
        for x01, y in data.epoch(256, gen):
            for g, b in zip(opt.param_groups, base):
                g["lr"] = b * M.lr_at(step, 1.0, spe // 10, total)
            x01, soft = M.mixup_cutmix(M.augment(x01, "basic"), y, n_classes, 0.0, 0.0, 0.1)
            _, loss = model(data.normalize(x01), soft)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
    sync(data.y["train"].device)
    minutes = (time.time() - t0) / 60
    ev = M.evaluate(model, data, nullcontext())
    return {"top1": ev["top1"], "minutes": minutes}


def full_deltas(base, tuned, pattern):
    """weight(after full fine-tuning) - weight(before), for every nn.Linear whose name matches."""
    import re
    pb = dict(base.named_parameters())
    out = {}
    for n, p in tuned.named_parameters():
        mod = n.rsplit(".", 1)[0]
        if n.endswith(".weight") and p.dim() == 2 and re.fullmatch(pattern, mod) and n in pb:
            out[mod] = (p.detach() - pb[n].detach()).float().cpu()
    return out


def rank_report(deltas, rs=(1, 4, 8, 16, 64)):
    """For each change: how many directions hold 90% of it, and how much a perfect rank-r LoRA could hold."""
    rep = {}
    for n, d in deltas.items():
        sv = L.spectrum(d)
        g = torch.randn_like(d)
        rep[n] = {"shape": list(d.shape), "rank90": L.energy_rank(sv, 0.9), "rank90_random": L.energy_rank(L.spectrum(g), 0.9),
                  "share": {r: L.best_rank_r_share(d, r) for r in rs}, "sv": (sv[:64] / sv[0]).tolist()}
    return rep


def save(task, res):
    json.dump(res, open(os.path.join(ROOT, "runs", f"{task}.json"), "w"), indent=1)


# ============================================================================ hybrid: ImageNet -> CIFAR-100
def hybrid():
    import modern_hybrid as M
    dev = M.pick_device()
    ctx = nullcontext()
    imnet = M.ImageData(os.path.join(PLAN, "ModernHybrid/data/imagenet64"), dev, dataset="imagenet64")
    cifar = M.ImageData(os.path.join(PLAN, "ModernHybrid/data/raw/cifar-100-binary"), dev, dataset="cifar100")
    for s in ("train", "test"):                        # 32x32 -> 64x64, the size the model was trained at
        cifar.x[s] = torch.cat([torch.nn.functional.interpolate(cifar.x[s][i:i + 5000].float(), size=(64, 64), mode="bilinear",
                                align_corners=False).round().clamp(0, 255).to(torch.uint8) for i in range(0, len(cifar.x[s]), 5000)])
    cifar.size = 64
    base = M.load_run(os.path.join(PLAN, "ModernHybrid/runs/modern_arch_2020_recipe"), dev)
    orig_head = copy.deepcopy(base.head)
    EP = 2
    ATTN, MLP = r"blocks\.\d+\.attn\.(q|kv|proj)", r"blocks\.\d+\.mlp\.(w_gate|w_up|w_down)"

    def imagenet_acc(m):
        h, m.head = m.head, orig_head
        a = M.evaluate(m, imnet, ctx, limit=10000)["top1"]
        m.head = h
        return a

    res = {"epochs": EP, "base_imagenet": imagenet_acc(copy.deepcopy(base)), "runs": {}}
    print(f"base ImageNet top-1 (first 10k val): {res['base_imagenet']:.2%}", flush=True)

    def run(name, targets=None, r=8, alpha=16.0, lr=1e-3, full=False, bn_eval=True, b_ratio=1.0, keep=False, **kw):
        m = copy.deepcopy(base)
        if full:
            for p in m.parameters():
                p.requires_grad_(True)
        elif targets:
            L.inject(m, targets, r, alpha, **kw)
        else:
            for p in m.parameters():
                p.requires_grad_(False)
        m.head = nn.Linear(base.cfg.attn_width, 100).to(dev)
        out = train_vision(M, m, cifar, EP, lr, 100, bn_eval=bn_eval, b_ratio=b_ratio, wd=0.05 if full else 0.0)
        out.update(L.count(m), adapter_kb=L.state_bytes(L.adapter_state(m)) / 1024, lr=lr, r=r)
        out["imagenet_on"] = imagenet_acc(m)
        if L.adapters(m):
            L.set_enabled(m, False)
            out["imagenet_off"] = imagenet_acc(m)
            L.set_enabled(m, True)
        res["runs"][name] = out
        print(f"{name:28s} top1 {out['top1']:.2%}  train {out['trainable']:,}  ImageNet on {out['imagenet_on']:.2%}"
              + (f" off {out['imagenet_off']:.2%}" if "imagenet_off" in out else "") + f"  {out['minutes']:.1f} min", flush=True)
        save("hybrid", res)
        return m if keep else None

    if "extra" in sys.argv:                            # the two variants that need a lower base learning rate
        res.update({k: v for k, v in json.load(open(os.path.join(ROOT, "runs", "hybrid.json"))).items() if k != "base_imagenet"})
        run("LoRA+ r=8 (B lr x16), lr 0.001", [ATTN], 8, lr=1e-3, b_ratio=16.0)
        run("rsLoRA r=64, lr 0.00125", [ATTN], 64, lr=1.25e-3, rslora=True)
        return save("hybrid", res)
    run("head only (linear probe)")
    for lr in (3e-4, 1e-3, 3e-3, 1e-2):
        run(f"lr {lr:g}", [ATTN], 8, lr=lr)
    best = max((v["top1"], v["lr"]) for k, v in res["runs"].items() if k.startswith("lr "))[1]
    res["best_lr"] = best
    for r in (1, 4, 16):
        run(f"rank {r}", [ATTN], r, lr=best)
    m64 = run("rank 64", [ATTN], 64, lr=best, keep=True)
    res["lora64_rank"] = rank_report({n: mod.delta().detach().cpu() for n, mod in m64.named_modules() if isinstance(mod, L.LoRALinear)})
    del m64
    run("targets: q only", [r"blocks\.\d+\.attn\.q"], 8, lr=best)
    run("targets: MLP only", [MLP], 8, lr=best)
    run("targets: attention + MLP", [ATTN, MLP], 8, lr=best)
    full = run("full fine-tune", full=True, lr=3e-4, bn_eval=False, keep=True)
    res["full_rank"] = rank_report(full_deltas(base, full, ATTN + "|" + MLP))
    del full
    run("DoRA r=8", [ATTN], 8, lr=best, dora=True)
    run("PiSSA r=8", [ATTN], 8, lr=best, init="pissa")
    run("LoRA+ r=8 (B lr x16)", [ATTN], 8, lr=best, b_ratio=16.0)
    run("rsLoRA r=64", [ATTN], 64, lr=best, rslora=True)
    run("BatchNorm left in train mode", [ATTN], 8, lr=best, bn_eval=False)
    save("hybrid", res)


# ============================================================================ ViT: 100 classes -> 20 superclasses
def vit():
    import modern_vit as M
    dev = M.pick_device()
    ctx = nullcontext()
    raw = os.path.join(PLAN, "ModernViT/data/raw/cifar-100-binary")
    coarse, fine = M.ImageData(raw, dev, label="coarse"), M.ImageData(raw, dev)
    base = M.load_run(os.path.join(PLAN, "ModernViT/runs/modern"), dev)
    orig_head = copy.deepcopy(base.head)
    EP = 2
    ATTN, MLP = r"blocks\.\d+\.attn\.(qkv|proj)", r"blocks\.\d+\.mlp\.(w_gate|w_up|w_down)"

    def fine_acc(m):
        h, m.head = m.head, orig_head
        a = M.evaluate(m, fine, ctx)["top1"]
        m.head = h
        return a

    res = {"epochs": EP, "base_fine": fine_acc(copy.deepcopy(base)), "runs": {}}
    print(f"base CIFAR-100 top-1: {res['base_fine']:.2%}", flush=True)

    def run(name, targets=None, r=8, lr=1e-3, full=False, keep=False, **kw):
        m = copy.deepcopy(base)
        if full:
            for p in m.parameters():
                p.requires_grad_(True)
        elif targets:
            L.inject(m, targets, r, 16.0, **kw)
        else:
            for p in m.parameters():
                p.requires_grad_(False)
        m.head = nn.Linear(base.cfg.d_model, 20).to(dev)
        out = train_vision(M, m, coarse, EP, lr, 20, wd=0.05 if full else 0.0)
        out.update(L.count(m), adapter_kb=L.state_bytes(L.adapter_state(m)) / 1024, lr=lr, r=r, fine_on=fine_acc(m))
        if L.adapters(m):
            L.set_enabled(m, False)
            out["fine_off"] = fine_acc(m)
            L.set_enabled(m, True)
        res["runs"][name] = out
        print(f"{name:28s} top1 {out['top1']:.2%}  train {out['trainable']:,}  100-class on {out['fine_on']:.2%}"
              + (f" off {out['fine_off']:.2%}" if "fine_off" in out else "") + f"  {out['minutes']:.1f} min", flush=True)
        save("vit", res)
        return m if keep else None

    run("head only (linear probe)")
    for r in (1, 4, 8, 16, 64):
        run(f"rank {r}", [ATTN], r)
    run("targets: attention + MLP", [ATTN, MLP], 8)
    run("DoRA r=8", [ATTN], 8, dora=True)
    full = run("full fine-tune", full=True, lr=3e-4, keep=True)
    res["full_rank"] = rank_report(full_deltas(base, full, ATTN + "|" + MLP))
    save("vit", res)


# ============================================================================ LLM: TinyStories -> Shakespeare
def llm():
    import modern_gpt as G
    dev = G.pick_device()
    tok = G.ByteBPE.load(os.path.join(PLAN, "ModernTransformer/data/tokenizer.json"))
    cache = os.path.join(ROOT, "runs", "shakespeare_ids.npy")
    if not os.path.exists(cache):
        text = open(os.path.join(PLAN, "ModernTransformer/data_shakespeare/input.txt"), encoding="utf-8").read()
        np.save(cache, np.array(tok.encode(text), dtype=np.uint16))
    ids = np.load(cache)
    n_val = len(ids) // 10
    sh = {"train": ids[:-n_val], "val": ids[-n_val:]}
    tiny = G.TokenStream(os.path.join(PLAN, "ModernTransformer/data"), "val")
    T, BS, STEPS = 256, 32, 300
    base = G.load_model(os.path.join(PLAN, "ModernTransformer/runs/modern"), dev)

    def batch(arr, gen):
        ix = torch.randint(len(arr) - T - 1, (BS,), generator=gen).tolist()
        x = torch.stack([torch.from_numpy(arr[i:i + T].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(arr[i + 1:i + 1 + T].astype(np.int64)) for i in ix])
        return x.to(dev), y.to(dev)

    @torch.no_grad()
    def losses(m):
        m.eval()
        out = {}
        for name, get in (("shakespeare", lambda g: batch(sh["val"], g)), ("tinystories", lambda g: tiny.batch(BS, T, dev, g))):
            g, tot = torch.Generator().manual_seed(0), 0.0
            for _ in range(20):
                x, y = get(g)
                m(x, y)
                tot += m.last_ce.item()
            out[name] = tot / 20
        return out

    def sample(m, prompt, seed=1):
        torch.manual_seed(seed)
        idx = torch.tensor([tok.encode(prompt)], device=dev)
        return tok.decode(G.generate(m, idx, 120, temperature=0.8, top_k=50, top_p=0.95)[0].tolist())

    res = {"tokens_train": int(len(sh["train"])), "tokens_val": int(len(sh["val"])), "steps": STEPS, "batch_tokens": BS * T,
           "base": losses(base), "runs": {}, "samples": {}}
    res["samples"]["base"] = sample(base, "ROMEO:\n")
    print(f"base: {res['base']}", flush=True)

    def run(name, targets=None, r=8, lr=2e-3, full=False, keep=False, **kw):
        m = copy.deepcopy(base)
        if full:
            for p in m.parameters():
                p.requires_grad_(True)
        else:
            L.inject(m, targets, r, 16.0, **kw)
        opt = torch.optim.AdamW(L.param_groups(m, lr, 0.0))
        bl = [g["lr"] for g in opt.param_groups]
        gen, t0 = torch.Generator().manual_seed(0), time.time()
        m.train()
        for step in range(STEPS):
            for g, b in zip(opt.param_groups, bl):
                g["lr"] = b * G.lr_at(step, 1.0, 30, STEPS)
            x, y = batch(sh["train"], gen)
            _, loss = m(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sync(dev)
        out = {"minutes": (time.time() - t0) / 60, "lr": lr, "r": r, **L.count(m),
               "adapter_kb": L.state_bytes(L.adapter_state(m)) / 1024, **{f"on_{k}": v for k, v in losses(m).items()}}
        if L.adapters(m):
            L.set_enabled(m, False)
            out.update({f"off_{k}": v for k, v in losses(m).items()})
            L.set_enabled(m, True)
        res["runs"][name] = out
        print(f"{name:28s} shakespeare {out['on_shakespeare']:.3f}  tinystories {out['on_tinystories']:.3f}"
              + (f" (off {out['off_tinystories']:.3f})" if "off_tinystories" in out else "")
              + f"  train {out['trainable']:,}  {out['minutes']:.1f} min", flush=True)
        save("llm", res)
        return m if keep else None

    QV, ATTN, FFN = r"blocks\.\d+\.attn\.(wq|wv)", r"blocks\.\d+\.attn\.(wq|wk|wv|wo)", r"blocks\.\d+\.ffn\.(w_gate|w_up|w_down)"
    for lr in (5e-4, 2e-3, 5e-3):
        run(f"lr {lr:g}", [QV], 8, lr=lr)
    best = min((v["on_shakespeare"], v["lr"]) for k, v in res["runs"].items() if k.startswith("lr "))[1]
    res["best_lr"] = best
    for r in (1, 4, 16, 64):
        run(f"rank {r}", [QV], r, lr=best)
    run("targets: all attention", [ATTN], 8, lr=best)
    m = run("targets: attention + FFN", [ATTN, FFN], 8, lr=best, keep=True)
    res["samples"]["lora"] = sample(m, "ROMEO:\n")
    L.set_enabled(m, False)
    res["samples"]["lora_off_tiny"] = sample(m, "Once upon a time")
    del m
    run("DoRA attention + FFN", [ATTN, FFN], 8, lr=best, dora=True)
    full = run("full fine-tune", full=True, lr=3e-4, keep=True)
    res["samples"]["full"] = sample(full, "ROMEO:\n")
    res["samples"]["full_tiny"] = sample(full, "Once upon a time")
    res["samples"]["base_tiny"] = sample(base, "Once upon a time")
    res["full_rank"] = rank_report(full_deltas(base, full, ATTN + "|" + FFN))
    save("llm", res)


if __name__ == "__main__":
    for task in ([a for a in sys.argv[1:] if a != "extra"] or ["all"]):
        for t in (("vit", "llm", "hybrid") if task == "all" else (task,)):
            t0 = time.time()
            {"hybrid": hybrid, "vit": vit, "llm": llm}[t]()
            print(f"=== {t} done in {(time.time() - t0) / 60:.1f} min", flush=True)
