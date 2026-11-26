"""tables.py - turns runs/{llm,vit,hybrid}.json into the numbers, tables and chart data of the tutorial."""
import statistics


def pct(v):
    return f"{v:.1%}"


def make(R, table):
    llm, vit, hyb = R["llm"], R["vit"], R["hybrid"]
    lr_, vr, hr = llm["runs"], vit["runs"], hyb["runs"]
    x, T = {}, {}
    x["n_runs"] = len(lr_) + len(vr) + len(hr)

    # ---------------------------------------------------------------- the three tasks
    T["tasks"] = table(["", "LLM (book 1)", "ViT (book 2)", "Hybrid (book 3)"], [
        ["Trained on", "TinyStories (children's stories)", "CIFAR-100, 100 classes", "ImageNet-1k, 1,000 classes, 64&times;64"],
        ["New task", "Shakespeare's plays", "the 20 CIFAR-100 superclasses", "CIFAR-100, 100 classes it never saw"],
        ["New data", f"{llm['tokens_train']:,} tokens", "50,000 images", "50,000 images, upsampled to 64&times;64"],
        ["Training per run", f"{llm['steps']} steps of {llm['batch_tokens']:,} tokens", f"{vit['epochs']} epochs", f"{hyb['epochs']} epochs"],
        ["Score", "loss on held-out Shakespeare (lower is better)", "top-1 on the 10,000 test images", "top-1 on the 10,000 test images"],
        ["Base model, before adapting", f"{llm['base']['shakespeare']:.2f}", f"{vr['head only (linear probe)']['top1']:.1%} with a new head only",
         f"{hr['head only (linear probe)']['top1']:.1%} with a new head only"],
        ["Old task, to measure forgetting", f"TinyStories loss {llm['base']['tinystories']:.3f}", f"100-class top-1 {vit['base_fine']:.1%}",
         f"ImageNet top-1 {hyb['base_imagenet']:.1%} (first 10,000 val images)"],
    ], num_from=9)

    # ---------------------------------------------------------------- is the change low-rank?
    def summary(rep):
        ks = list(rep.values())
        return {"rank90": statistics.median(v["rank90"] for v in ks), "rand": statistics.median(v["rank90_random"] for v in ks),
                "s8": statistics.median(v["share"]["8"] for v in ks), "s64": statistics.median(v["share"]["64"] for v in ks),
                "n": len(ks), "lo": min(v["rank90"] for v in ks), "hi": max(v["rank90"] for v in ks)}
    S = {"LLM": summary(llm["full_rank"]), "ViT": summary(vit["full_rank"]), "Hybrid": summary(hyb["full_rank"])}
    T["fullrank"] = table(["Full fine-tune, every adapted matrix", "matrices", "directions for 90% (median)", "range",
                           "a random matrix of the same shape", "best rank-8 share", "best rank-64 share"],
                          [[k, v["n"], f"{v['rank90']:.0f}", f"{v['lo']}&ndash;{v['hi']}", f"{v['rand']:.0f}", pct(v["s8"]), pct(v["s64"])]
                           for k, v in S.items()])
    for k, v in S.items():
        x[f"{k.lower()}_rank90"], x[f"{k.lower()}_s8"], x[f"{k.lower()}_rand"] = v["rank90"], v["s8"], v["rand"]
    l64 = hyb["lora64_rank"]
    x["lora64_rank90"] = statistics.median(v["rank90"] for v in l64.values())
    x["lora64_rank90_hi"] = max(v["rank90"] for v in l64.values())
    pick = {"LLM": "blocks.2.attn.wq", "ViT": "blocks.2.attn.qkv", "Hybrid": "blocks.2.attn.q"}
    spectra = {k: R[{"LLM": "llm", "ViT": "vit", "Hybrid": "hybrid"}[k]]["full_rank"][n]["sv"] for k, n in pick.items()}
    spectra["Hybrid, LoRA r=64"] = l64["blocks.2.attn.q"]["sv"]

    # ---------------------------------------------------------------- rank
    def rank_rows(runs, key, fmt, extra=None):
        rows = []
        for r in (1, 4, 8, 16, 64):
            name = f"rank {r}" if f"rank {r}" in runs else next(k for k, v in runs.items() if k.startswith("lr ") and v["r"] == r
                                                               and v["lr"] == extra)
            v = runs[name]
            rows.append([f"r = {r}", f"{v['trainable']:,}", fmt(v[key])])
        return rows
    best_llm_lr, best_h_lr = llm["best_lr"], hyb["best_lr"]
    T["rank_llm"] = table(["LLM, wq + wv", "trainable", "Shakespeare loss"], rank_rows(lr_, "on_shakespeare", lambda v: f"{v:.3f}", best_llm_lr))
    T["rank_vit"] = table(["ViT, qkv + proj", "trainable", "superclass top-1"], rank_rows(vr, "top1", pct))
    T["rank_hyb"] = table(["Hybrid, q + kv + proj", "trainable", "CIFAR-100 top-1"], rank_rows(hr, "top1", pct, best_h_lr))
    x["vit_rank_spread"] = 100 * (max(vr[f"rank {r}"]["top1"] for r in (1, 4, 8, 16, 64)) - min(vr[f"rank {r}"]["top1"] for r in (1, 4, 8, 16, 64)))

    def hget(r):
        return hr[f"rank {r}"] if f"rank {r}" in hr else next(v for k, v in hr.items() if k.startswith("lr ") and v["lr"] == best_h_lr)
    x["hyb_r1"], x["hyb_r8"], x["hyb_r64"] = hget(1)["top1"], hget(8)["top1"], hget(64)["top1"]
    x["llm_r1"], x["llm_r64"] = lr_["rank 1"]["on_shakespeare"], lr_["rank 64"]["on_shakespeare"]
    x["llm_r8"] = next(v for k, v in lr_.items() if k.startswith("lr ") and v["lr"] == best_llm_lr)["on_shakespeare"]
    x["vit_r1"], x["vit_r8"], x["vit_r64"] = vr["rank 1"]["top1"], vr["rank 8"]["top1"], vr["rank 64"]["top1"]

    # ---------------------------------------------------------------- learning rate
    T["lr_llm"] = table(["LLM LoRA r=8, wq + wv", "Shakespeare loss (new)", "TinyStories loss, adapter on (old)", "adapter off"],
                        [[f"lr {v['lr']:g}", f"{v['on_shakespeare']:.3f}", f"{v['on_tinystories']:.3f}", f"{v['off_tinystories']:.3f}"]
                         for k, v in lr_.items() if k.startswith("lr ")])
    T["lr_hyb"] = table(["Hybrid LoRA r=8, attention", "CIFAR-100 top-1 (new)", "ImageNet top-1, adapter on (old)", "adapter off"],
                        [[f"lr {v['lr']:g}", pct(v["top1"]), pct(v["imagenet_on"]), pct(v["imagenet_off"])]
                         for k, v in hr.items() if k.startswith("lr ")])
    x["best_llm_lr"], x["best_h_lr"] = best_llm_lr, best_h_lr

    # ---------------------------------------------------------------- which layers
    q8 = next(v for k, v in lr_.items() if k.startswith("lr ") and v["lr"] == best_llm_lr)
    h8 = next(v for k, v in hr.items() if k.startswith("lr ") and v["lr"] == best_h_lr)
    T["targets"] = table(["Model", "Adapted layers (r = 8 unless noted)", "trainable", "score"], [
        ["LLM", "wq, wv (the LoRA paper's default)", f"{q8['trainable']:,}", f"{q8['on_shakespeare']:.3f} loss"],
        ["LLM", "wq, wv at r = 64", f"{lr_['rank 64']['trainable']:,}", f"{lr_['rank 64']['on_shakespeare']:.3f} loss"],
        ["LLM", "all of attention: wq, wk, wv, wo", f"{lr_['targets: all attention']['trainable']:,}", f"{lr_['targets: all attention']['on_shakespeare']:.3f} loss"],
        ["LLM", "attention + feed-forward", f"{lr_['targets: attention + FFN']['trainable']:,}", f"<b>{lr_['targets: attention + FFN']['on_shakespeare']:.3f}</b> loss"],
        ["LLM", "full fine-tune (every weight)", f"{lr_['full fine-tune']['trainable']:,}", f"{lr_['full fine-tune']['on_shakespeare']:.3f} loss"],
        ["ViT", "qkv, proj", f"{vr['rank 8']['trainable']:,}", pct(vr["rank 8"]["top1"])],
        ["ViT", "attention + MLP", f"{vr['targets: attention + MLP']['trainable']:,}", f"<b>{pct(vr['targets: attention + MLP']['top1'])}</b>"],
        ["ViT", "full fine-tune", f"{vr['full fine-tune']['trainable']:,}", pct(vr["full fine-tune"]["top1"])],
        ["Hybrid", "q only", f"{hr['targets: q only']['trainable']:,}", pct(hr["targets: q only"]["top1"])],
        ["Hybrid", "q, kv, proj", f"{h8['trainable']:,}", pct(h8["top1"])],
        ["Hybrid", "MLP only", f"{hr['targets: MLP only']['trainable']:,}", pct(hr["targets: MLP only"]["top1"])],
        ["Hybrid", "attention + MLP", f"{hr['targets: attention + MLP']['trainable']:,}", f"<b>{pct(hr['targets: attention + MLP']['top1'])}</b>"],
        ["Hybrid", "full fine-tune", f"{hr['full fine-tune']['trainable']:,}", pct(hr["full fine-tune"]["top1"])],
    ], num_from=2)
    x.update(llm_qv=q8["on_shakespeare"], llm_attn=lr_["targets: all attention"]["on_shakespeare"],
             llm_all=lr_["targets: attention + FFN"]["on_shakespeare"], llm_full=lr_["full fine-tune"]["on_shakespeare"],
             llm_full_tiny=lr_["full fine-tune"]["on_tinystories"], llm_all_tiny=lr_["targets: attention + FFN"]["on_tinystories"],
             llm_base_sh=llm["base"]["shakespeare"], llm_base_tiny=llm["base"]["tinystories"],
             vit_attn=vr["rank 8"]["top1"], vit_all=vr["targets: attention + MLP"]["top1"], vit_full=vr["full fine-tune"]["top1"],
             vit_probe=vr["head only (linear probe)"]["top1"],
             hyb_attn=h8["top1"], hyb_q=hr["targets: q only"]["top1"], hyb_mlp=hr["targets: MLP only"]["top1"],
             hyb_all=hr["targets: attention + MLP"]["top1"], hyb_full=hr["full fine-tune"]["top1"], hyb_probe=hr["head only (linear probe)"]["top1"],
             llm_all_train=lr_["targets: attention + FFN"]["trainable"], llm_full_train=lr_["full fine-tune"]["trainable"],
             vit_all_train=vr["targets: attention + MLP"]["trainable"], vit_full_train=vr["full fine-tune"]["trainable"])
    x["hyb_gap"] = 100 * (x["hyb_full"] - x["hyb_all"])
    x["llm_gap"] = x["llm_all"] - x["llm_full"]
    x["vit_train_ratio"] = x["vit_full_train"] / x["vit_all_train"]
    x["llm_train_ratio"] = x["llm_full_train"] / x["llm_all_train"]

    # ---------------------------------------------------------------- forgetting
    T["forget"] = table(["Old task after learning the new one", "LLM: TinyStories loss", "ViT: 100-class top-1", "Hybrid: ImageNet top-1"], [
        ["Base model", f"{llm['base']['tinystories']:.3f}", pct(vit["base_fine"]), pct(hyb["base_imagenet"])],
        ["Full fine-tune", f"{lr_['full fine-tune']['on_tinystories']:.3f}", pct(vr["full fine-tune"]["fine_on"]), pct(hr["full fine-tune"]["imagenet_on"])],
        ["LoRA, attention + MLP/FFN, adapter on", f"{lr_['targets: attention + FFN']['on_tinystories']:.3f}", pct(vr["targets: attention + MLP"]["fine_on"]),
         pct(hr["targets: attention + MLP"]["imagenet_on"])],
        ["LoRA, same adapter switched off", f"{lr_['targets: attention + FFN']['off_tinystories']:.3f}", pct(vr["targets: attention + MLP"]["fine_off"]),
         pct(hr["targets: attention + MLP"]["imagenet_off"])],
    ])
    x.update(vit_full_fine=vr["full fine-tune"]["fine_on"], vit_lora_fine=vr["targets: attention + MLP"]["fine_on"], vit_base_fine=vit["base_fine"],
             hyb_full_imnet=hr["full fine-tune"]["imagenet_on"], hyb_lora_imnet=hr["targets: attention + MLP"]["imagenet_on"],
             hyb_base_imnet=hyb["base_imagenet"])
    x["off_exact"] = all(abs(v.get("off_tinystories", llm["base"]["tinystories"]) - llm["base"]["tinystories"]) < 1e-9 for v in lr_.values()) and \
        all(v.get("fine_off", vit["base_fine"]) == vit["base_fine"] for v in vr.values())

    # ---------------------------------------------------------------- BatchNorm trap
    bt, ok = hr["BatchNorm left in train mode"], h8
    T["bn"] = table(["Hybrid LoRA r=8, attention", "CIFAR-100 top-1", "ImageNet, adapter on", "ImageNet, adapter off"], [
        ["BatchNorm frozen (eval mode)", pct(ok["top1"]), pct(ok["imagenet_on"]), pct(ok["imagenet_off"])],
        ["BatchNorm left in train mode", pct(bt["top1"]), pct(bt["imagenet_on"]), pct(bt["imagenet_off"])],
    ])
    x.update(bn_off_ok=ok["imagenet_off"], bn_off_bad=bt["imagenet_off"], bn_top_ok=ok["top1"], bn_top_bad=bt["top1"])

    # ---------------------------------------------------------------- variants
    lr8 = {v["lr"]: v for k, v in hr.items() if k.startswith("lr ")}
    vrows = [("LoRA r=8", lr8[best_h_lr], best_h_lr), ("DoRA r=8", hr["DoRA r=8"], best_h_lr), ("PiSSA r=8", hr["PiSSA r=8"], best_h_lr),
             ("LoRA+ r=8 (B lr &times;16)", hr["LoRA+ r=8 (B lr x16)"], best_h_lr), ("LoRA r=8", lr8[1e-3], 1e-3),
             ("LoRA+ r=8 (B lr &times;16)", hr["LoRA+ r=8 (B lr x16), lr 0.001"], 1e-3),
             ("LoRA r=64, scale 16/64 = 0.25", hr["rank 64"], best_h_lr), ("rsLoRA r=64, scale 16/8 = 2", hr["rsLoRA r=64"], best_h_lr),
             ("rsLoRA r=64, scale 2", hr["rsLoRA r=64, lr 0.00125"], 1.25e-3)]
    T["variants"] = table(["Hybrid, attention", "learning rate", "trainable", "CIFAR-100 top-1"],
                          [[k, f"{lr:g}", f"{v['trainable']:,}", pct(v["top1"]) if v["top1"] > 0.2 else f"<span class=o>{pct(v['top1'])} (diverged)</span>"]
                           for k, v, lr in vrows])
    x.update(plus_bad=hr["LoRA+ r=8 (B lr x16)"]["top1"], plus_ok=hr["LoRA+ r=8 (B lr x16), lr 0.001"]["top1"], l8_1e3=lr8[1e-3]["top1"],
             rs_bad=hr["rsLoRA r=64"]["top1"], rs_ok=hr["rsLoRA r=64, lr 0.00125"]["top1"])
    x.update(dora_h=hr["DoRA r=8"]["top1"], pissa_h=hr["PiSSA r=8"]["top1"], plus_h=hr["LoRA+ r=8 (B lr x16)"]["top1"],
             rs64=hr["rsLoRA r=64"]["top1"], l64=hr["rank 64"]["top1"], dora_v=vr["DoRA r=8"]["top1"],
             dora_llm=lr_["DoRA attention + FFN"]["on_shakespeare"])

    # ---------------------------------------------------------------- sizes
    def mb(n):
        return n * 4 / 2 ** 20
    T["sizes"] = table(["What you ship", "LLM", "ViT", "Hybrid"], [
        ["The base model, fp32 (shared)", f"{mb(lr_['full fine-tune']['total']):.1f} MB", f"{mb(vr['full fine-tune']['total']):.1f} MB",
         f"{mb(hr['full fine-tune']['total']):.1f} MB"],
        ["A full fine-tune: one more copy per task", f"{mb(lr_['full fine-tune']['total']):.1f} MB", f"{mb(vr['full fine-tune']['total']):.1f} MB",
         f"{mb(hr['full fine-tune']['total']):.1f} MB"],
        ["A LoRA adapter r = 8, attention + MLP/FFN (+ new head)", f"{lr_['targets: attention + FFN']['adapter_kb'] / 1024:.2f} MB",
         f"{vr['targets: attention + MLP']['adapter_kb'] / 1024:.2f} MB", f"{hr['targets: attention + MLP']['adapter_kb'] / 1024:.2f} MB"],
        ["A LoRA adapter r = 1", f"{lr_['rank 1']['adapter_kb']:.0f} KB", f"{vr['rank 1']['adapter_kb']:.0f} KB", f"{hr['rank 1']['adapter_kb']:.0f} KB"],
    ])
    x["adapter_ratio_llm"] = lr_["full fine-tune"]["total"] * 4 / 1024 / lr_["targets: attention + FFN"]["adapter_kb"]
    x["minutes_lora_llm"] = lr_["targets: attention + FFN"]["minutes"] * 60
    x["minutes_full_llm"] = lr_["full fine-tune"]["minutes"] * 60

    samples = llm["samples"]
    for k, v in samples.items():
        x[f"sample_{k}"] = v.replace("<|endoftext|>", "⏎").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    x["samples_identical"] = samples["lora_off_tiny"] == samples["base_tiny"]

    # ---------------------------------------------------------------- sentences that depend on the hybrid's numbers
    x["hyb_text_targets"] = (f"q alone reaches {pct(x['hyb_q'])}, all of attention {pct(x['hyb_attn'])}, the MLP alone {pct(x['hyb_mlp'])} and "
                             f"attention + MLP {pct(x['hyb_all'])}. The full fine-tune is still {100 * (x['hyb_full'] - x['hyb_all']):.1f} points higher "
                             f"({pct(x['hyb_full'])}): learning 100 new classes from a model trained at a different image scale is a bigger change "
                             f"than the ViT's, and the conv stages, which LoRA leaves frozen here, would have to adapt too.")
    x["lr_ratio_llm"] = best_llm_lr / lr_["full fine-tune"]["lr"]
    x["vit_forget_full"] = 100 * (vit["base_fine"] - vr["full fine-tune"]["fine_on"])
    x["hyb_text_forget"] = (f"The hybrid forgets most of all. The full fine-tune takes ImageNet from {pct(hyb['base_imagenet'])} to "
                            f"<strong>{pct(x['hyb_full_imnet'])}</strong>; LoRA with its adapter on keeps {pct(x['hyb_lora_imnet'])}, and the learning-rate "
                            f"table in chapter 13 shows the same trade: the adapter's ImageNet score falls step by step as the learning rate rises.")
    x["samples_identical_text"] = "identical" if x["samples_identical"] else "NOT identical"
    x["bn_text"] = (f"Both runs learn CIFAR-100 equally well ({pct(x['bn_top_ok'])} and {pct(x['bn_top_bad'])}). But with BatchNorm left in train "
                    f"mode, switching the adapter off no longer brings the old model back: ImageNet is at <strong>{pct(x['bn_off_bad'])}</strong> "
                    f"instead of {pct(x['bn_off_ok'])}. Two epochs of CIFAR-100 statistics overwrote the running mean and variance that the "
                    f"frozen ImageNet weights depend on, and no adapter weight was involved at all.")
    x["variants_text"] = (f"<strong>DoRA</strong> ({pct(x['dora_h'])}) and <strong>PiSSA</strong> ({pct(x['pissa_h'])}) land within a point of plain LoRA "
                          f"({pct(x['hyb_r8'])}). <strong>LoRA+</strong> and <strong>rsLoRA</strong> both make the effective step bigger: LoRA+ by "
                          f"multiplying B's learning rate by 16, rsLoRA at rank 64 by an 8&times; larger scale. At the learning rate that was best for "
                          f"plain LoRA ({best_h_lr:g}) both diverged, to {pct(x['plus_bad'])} and {pct(x['rs_bad'])}: a first run of this lab got exactly "
                          f"that. Re-run with the step size matched, LoRA+ gives {pct(x['plus_ok'])} against {pct(x['l8_1e3'])} for plain LoRA at the same "
                          f"learning rate (within noise), and rsLoRA {pct(x['rs_ok'])} against {pct(x['hyb_r64'])} for plain LoRA at rank 64. Neither "
                          f"helped here. The lesson that transfers: these variants change the effective learning rate, so the learning rate has to be "
                          f"tuned again with them.")

    def kind(n):
        return "full" if n.startswith("full") else "bn" if n.startswith("BatchNorm") else "probe" if n.startswith("head only") else "lora"
    trade = {
        "LLM": {"points": [{"name": n, "new": v["on_shakespeare"], "old": v["on_tinystories"], "kind": kind(n)} for n, v in lr_.items()],
                "base_old": llm["base"]["tinystories"], "new_lower": True, "old_lower": True, "pct": False,
                "new_label": "Shakespeare loss", "old_label": "TinyStories loss"},
        "ViT": {"points": [{"name": n, "new": v["top1"], "old": v["fine_on"], "kind": kind(n)} for n, v in vr.items()],
                "base_old": vit["base_fine"], "new_lower": False, "old_lower": False, "pct": True,
                "new_label": "superclass top-1", "old_label": "100-class top-1"},
        "Hybrid": {"points": [{"name": n, "new": v["top1"], "old": v["imagenet_on"], "kind": kind(n)} for n, v in hr.items() if v["top1"] > 0.2],
                   "base_old": hyb["base_imagenet"], "new_lower": False, "old_lower": False, "pct": True,
                   "new_label": "CIFAR-100 top-1", "old_label": "ImageNet top-1"}}
    data = {"tradeoff": trade, "spectra": spectra, "shapes": {"LLM wq (384x384)": [384, 384], "LLM ffn (1024x384)": [1024, 384],
                                          "ViT qkv (768x256)": [768, 256], "Hybrid q (256x256)": [256, 256]}}
    return x, T, data
