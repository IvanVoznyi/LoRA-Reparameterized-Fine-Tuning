"""build_lora.py - lora.py + runs/*.json -> lora_book.html.

Every line of lora.py appears in the page once, in file order (asserted). Every number comes from runs/*.json (lab.py)
or from running the checks.
  python build_lora.py
"""
import contextlib
import html
import io
import json
import os
import re
import numpy as np
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # the folder above python/: the page, its templates and runs/
PLAN = os.path.dirname(ROOT)
BOOK_DIR = os.path.join(PLAN, "ModernTransformer")
sys.path.insert(0, HERE)


def split_units(src):
    b = open(os.path.join(BOOK_DIR, "build.py")).read()
    ns = {"re": re}
    exec(b[b.index("def split_units"): b.index("def highlight_safe")], ns)
    return ns["split_units"](src)


FOCUS = {   # for each variant: which lines of lora.py implement it (start text, end text, key line texts), how to turn it on, a walk
    "lora": {"blocks": [("def __init__(self, base", "rslora: bool = False", []), ("self.scale = alpha / math.sqrt(r)", "nn.init.kaiming_uniform_", ["self.scale = alpha", "self.A = nn.Parameter", "self.B = nn.Parameter(torch.zeros", "nn.init.kaiming_uniform_"]),
                        ("def forward(self, x", "return self.base(x)", []), ("return self.base(x) + (self.drop(x)", "return self.base(x) + (self.drop(x)", ["return self.base(x) + (self.drop(x)"])],
             "use": 'inject(model, [r"blocks\\.\\d+\\.attn\\.(q|kv|proj)"], r=8, alpha=16)',
             "walk": ["<b>A</b> starts random (the same start as an <code>nn.Linear</code>); <b>B</b> starts at <b>zero</b>, so the adapter begins as an exact no-op.",
                      "<b>s = &alpha; / r</b>: with &alpha; = 16 and r = 8, s = 2.",
                      "<code>forward</code> never builds B&middot;A: it computes <code>x &middot; A<sup>T</sup> &middot; B<sup>T</sup></code>, down to r numbers and back up, and adds it to the frozen layer's output.",
                      "Every other variant below changes exactly one of these lines, or adds one."]},
    "rslora": {"blocks": [("def __init__(self, base", "rslora: bool = False", ["rslora: bool = False"]), ("self.scale = alpha / math.sqrt(r)", "self.scale = alpha / math.sqrt(r)", ["self.scale = alpha / math.sqrt(r)"])],
               "use": "inject(model, targets, r=64, alpha=16, rslora=True)",
               "walk": ["One flag, <code>rslora=True</code>, and one line: the scale becomes <b>&alpha; / &radic;r</b> instead of &alpha; / r.",
                        "Nothing else changes: the same A, B, forward, merge. Only how strongly B&middot;A is applied.",
                        "At r = 64 that is 8&times; LoRA's scale, so lower the learning rate with it (chapter 17 measured both diverging at plain LoRA's best rate)."]},
    "dora": {"blocks": [("def __init__(self, base", "rslora: bool = False", ["dora: bool = False"]), ("self.m = nn.Parameter(w.detach()", "self.m = nn.Parameter(w.detach()", ["self.m = nn.Parameter(w.detach()"]),
                        ("def adapted_weight(self)", "return w", ["if self.m is not None:", "w = w * (self.m / w.norm"]),
                        ("def forward(self, x", "return self.base(x)", []), ("if self.m is not None:\n            w = self.base.weight", "return y + self.base.bias", ["g = self.m / w.norm(dim=1).detach()", "y = F.linear(self.drop(x), w) * g"])],
             "use": "inject(model, targets, r=8, alpha=16, dora=True)",
             "walk": ["<code>self.m</code>: one trainable number per output row, starting at that row's length in W (<code>w.norm(dim=1)</code>). The only new parameters.",
                      "<code>adapted_weight</code>: take W + s&middot;B&middot;A as before, then rescale every row to length m. The direction comes from W + s&middot;B&middot;A, the length from m.",
                      "<code>forward</code> needs the whole adapted matrix to know each row's length, so DoRA computes <code>F.linear(x, w)</code> instead of LoRA's cheap two-step product, then multiplies each output by <code>g = m / |row|</code>.",
                      "<code>.detach()</code> on the norm: the DoRA paper treats the row lengths as constants in the backward pass, which saves memory with little effect on quality."]},
    "pissa": {"blocks": [("def __init__(self, base", "rslora: bool = False", ["init: str = \"lora\""]), ("if init == \"pissa\":", "self._init_pissa()", ["if init == \"pissa\":", "self._init_pissa()"]),
                         ("@torch.no_grad()\n    def _init_pissa", "self.base.weight.sub_", ["U, S, Vh = torch.linalg.svd", "self.B.copy_", "self.A.copy_", "self.base.weight.sub_"])],
              "use": 'inject(model, targets, r=8, alpha=16, init="pissa")',
              "walk": ["<code>torch.linalg.svd</code> splits W into its directions, strongest first: W = U&middot;S&middot;V<sup>T</sup>.",
                       "<code>B</code> and <code>A</code> take the top r directions, each with the square root of its strength (divided by s), so that s&middot;B&middot;A is exactly W's principal part.",
                       "<code>self.base.weight.sub_(...)</code>: that part is subtracted from the frozen weight. The layer's output is unchanged at the start.",
                       "That last line is why PiSSA's off switch does not give back the original model: the frozen weight itself was edited."]},
    "loraplus": {"blocks": [("def param_groups(model", "return [g for g in out if g[\"params\"]]", ['groups["B" if n.endswith(".B")', '{"params": groups["B"], "lr": lr * b_ratio'])],
                 "use": "opt = torch.optim.AdamW(param_groups(model, lr=1e-3, b_ratio=16))",
                 "walk": ["LoRA+ does not touch <code>LoRALinear</code> at all: the layer is plain LoRA.",
                          "<code>param_groups</code> sorts the trainable parameters into A matrices, B matrices and the rest, by name.",
                          "The B group gets <code>lr * b_ratio</code>: with b_ratio = 16, B learns 16&times; faster than A.",
                          "Lower the base learning rate with it: at plain LoRA's best rate, the 16&times; on B overshot on the real hybrid (chapter 17)."]},
}


def code_focus(src):
    """For each variant: the lines of lora.py that implement it, with their real line numbers; key lines marked."""
    lines = src.split("\n")
    out = []
    for kind, spec in FOCUS.items():
        rows, last = [], None
        for start, end, keys in spec["blocks"]:
            i = next(k for k in range(len(lines)) if lines[k].strip().startswith(start.split("\n")[0].strip()) and
                     ("\n" not in start or lines[k + 1].strip().startswith(start.split("\n")[1].strip())))
            j = next(k for k in range(i, len(lines)) if end.split("\n")[-1].strip() in lines[k])
            if last is not None and i > last + 1:
                rows.append('<div class="cf-gap">&#8942;</div>')
            for k in range(i, j + 1):
                key = any(t in lines[k] for t in keys)
                rows.append(f'<div class="cf-ln{" k" if key else ""}"><span class="cf-no">{k + 1}</span><code class="cf-c">{html.escape(lines[k])}</code></div>')
            last = j
        walk = "".join(f"<li>{w}</li>" for w in spec["walk"])
        out.append(f'<div class="cf-panel" data-k="{kind}" hidden><figure class="code cf-fig"><figcaption><span class="file">lora.py</span>'
                   f'<span class="unit">the lines that make it {kind.replace("lora", "LoRA").replace("rsLoRA", "rsLoRA").replace("plus", "+").replace("dora", "DoRA").replace("pissa", "PiSSA")}</span></figcaption>'
                   f'<div class="cf-body">{"".join(rows)}</div></figure>'
                   f'<div class="cf-use"><span>Turn it on:</span><code>{html.escape(spec["use"])}</code></div><ol class="walk">{walk}</ol></div>')
    return "".join(out)


def copy_ready():
    """variants.py split at its "# %% [v:name]" markers: one complete, copy-ready block per method."""
    src = open(os.path.join(HERE, "variants.py")).read()
    parts = re.split(r"^# %% \[v:(\w+)\]\n", src, flags=re.M)
    blocks = {parts[k]: parts[k + 1].strip() for k in range(1, len(parts) - 1, 2)}
    opt = blocks["loraplus"].replace("import torch\n", "", 1).strip()          # LoRA+ = the LoRA layer + an optimizer
    blocks["loraplus"] = blocks["lora"] + "\n\n\n" + opt
    names = {"lora": "LoRA", "rslora": "rsLoRA", "dora": "DoRA", "pissa": "PiSSA", "loraplus": "LoRA+"}
    out = []
    for k, nm in names.items():                       # hidden: the class block below swaps to these
        cls = "LoRALinear + loraplus_optimizer" if k == "loraplus" else re.search(r"^(?:class|def) (\w+)", blocks[k], re.M).group(1)
        out.append(f'<template id="cls-{k}" data-name="{nm}" data-cls="{cls}">{html.escape(blocks[k], quote=False)}</template>')
    return "".join(out)


def table(head, rows, num_from=1):
    th = "".join(f"<th{' class=num' if i >= num_from else ''}>{h}</th>" for i, h in enumerate(head))
    body = "".join("<tr>" + "".join(f"<td{' class=num' if i >= num_from else ''}>{c}</td>" for i, c in enumerate(r)) + "</tr>"
                   for r in rows)
    return f'<div class="tablewrap"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def main():
    src = open(os.path.join(HERE, "lora.py")).read()
    units = split_units(src)
    total = src.count("\n") + 1
    page = open(os.path.join(ROOT, "lora_template.html")).read()
    page = page.replace("@@PART3@@", open(os.path.join(ROOT, "part3.html")).read())
    page = page.replace("@@PART4@@", open(os.path.join(ROOT, "part4.html")).read())
    for k, path in (("LLM", "llm/"), ("VIT", "vit/"), ("HYB", "hybrid/")):   # the earlier books, as deployed
        page = page.replace(f"@@{k}_URL@@", "https://ivanvoznyi.github.io/Transformer-Deep-Learning/" + path)
    placed = []

    def unit_html(m):
        name = m.group(1)
        u = next((u for u in units if u[0] == name), None)
        assert u is not None, f"unknown unit {name}"
        placed.append(name)
        nm, start, text = u
        end = start + text.count("\n")
        pct = round(100 * end / total)
        label = nm.replace(":pre", " (top of file)") if ":pre" in nm else nm
        return (f'<figure class="code"><figcaption><span class="file">lora.py</span><span class="lines">lines {start}&ndash;{end}</span>'
                f'<span class="unit">{html.escape(label)}</span><span class="prog" title="how much of the file you have written by now">'
                f'<i style="--w:{pct}%"></i><b>{pct}%</b></span><button class="copy" type="button">Copy</button></figcaption>'
                f'<pre><code class="language-python">{html.escape(text, quote=False)}</code></pre></figure>')
    import make_single                                  # one file per method, regenerated and checked on every build
    make_single.main()
    files = "".join(f'<template id="file-{k}" data-name="{nm}" data-file="lora_{k}.py">'
                    f'{html.escape(open(os.path.join(HERE, "single", f"lora_{k}.py")).read(), quote=False)}</template>'
                    for k, nm in make_single.NAMES.items())
    page = page.replace("@@CODEFOCUS@@", code_focus(src)).replace("@@COPYREADY@@", copy_ready()).replace("@@SINGLEFILES@@", files)
    page = re.sub(r"@@UNIT:([\w:]+)@@", unit_html, page)
    want = [u[0] for u in units]
    assert placed == want, f"units missing or out of order: {[n for n in want if n not in placed]}"

    import lora
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        lora.run_all_checks()
    page = page.replace("@@CHECKS@@", html.escape(buf.getvalue().strip()))

    R = {t: json.load(open(os.path.join(ROOT, "runs", f"{t}.json"))) for t in ("llm", "vit", "hybrid")}
    import tables
    x, T, data = tables.make(R, table)
    # ---- chapter 20: which combinations of methods start as an exact no-op (measured on the spot)
    import lora as LL
    torch_ = __import__("torch")
    torch_.manual_seed(0)
    xx = torch_.randn(8, 16)
    mm_ = LL._tiny()
    y0 = mm_(xx)
    LL.inject(mm_, [r"[02]"], r=4, dora=True, init="pissa")
    x["combo_pd"] = (mm_(xx) - y0).abs().max().item()
    # ---- chapter 18: merging, method by method (merge.py, measured on the spot)
    import merge as MG
    x.update({f"mg_{k}": v for k, v in MG.measure().items()})
    x["mg_err_max"] = max(x[f"mg_err_{k}"] for k in ("lora", "rslora", "dora", "pissa", "loraplus"))
    x["mg_adapter_params"] = x["mg_params_before_lora"] - x["mg_params_original"]
    x["mg_dora_extra"] = x["mg_params_before_dora"] - x["mg_params_before_lora"]
    x["mg_dora_sub_x"] = x["mg_subtract_dora"]
    # ---- chapter 21: classifier -> person segmentation (segment.py)
    S = json.load(open(os.path.join(ROOT, "runs", "segment.json")))
    sr = S["runs"]
    fr, lo, fu, sc = (sr[k] for k in ("frozen backbone + new head", "LoRA r=16 + new head", "full fine-tune + new head", "from scratch"))
    x.update(seg_steps=500, seg_frozen=fr["test_iou"], seg_lora=lo["test_iou"], seg_full=fu["test_iou"], seg_scratch=sc["test_iou"],
             seg_scratch_train=sc["train_iou"], seg_lora_gain=100 * (lo["test_iou"] - fr["test_iou"]),
             seg_ratio=fu["trainable_backbone"] / lo["trainable_backbone"], seg_base_imnet=S["base_imagenet"],
             seg_full_imnet=fu["imagenet_on"], seg_lora_imnet=lo["imagenet_on"], seg_lora_off=lo["imagenet_off"], seg_mb=lo["adapter_kb"] / 1024, seg_model_mb=(fu["trainable_backbone"] + fu["trainable_head"]) * 4 / 2 ** 20)
    def pc(v):
        return f"{v:.1%}"
    b1, b4 = S["both"]["1"], S["both"]["4"]
    x.update(seg_lora_m=lo["trainable_backbone"] / 1e6, both_iou=b1["test_iou"], both_imnet=b1["imagenet_on"],
             both_imnet_drop=100 * (S["base_imagenet"] - b1["imagenet_on"]), both_vs_frozen=100 * (b1["test_iou"] - fr["test_iou"]),
             both_vs_seg=100 * (lo["test_iou"] - b1["test_iou"]), seg_only_drop=100 * (S["base_imagenet"] - lo["imagenet_on"]),
             both4_imnet=b4["imagenet_on"], both4_iou=b4["test_iou"])
    T["both"] = table(["Both tasks from one forward pass", "mask IoU (2 unseen photos)", "ImageNet top-1, same pass", "old skill lost, points"],
                      [[n, pc(i), f"{c:.2%}", f"{100 * (S['base_imagenet'] - c):.1f}"] for n, i, c in (
                          ("frozen backbone, two heads (no adapter)", fr["test_iou"], fr["imagenet_on"]),
                          ("LoRA trained for segmentation only", lo["test_iou"], lo["imagenet_on"]),
                          ("<b>LoRA trained for both</b>, distillation &lambda; = 1", b1["test_iou"], b1["imagenet_on"]),
                          ("LoRA trained for both, distillation &lambda; = 4", b4["test_iou"], b4["imagenet_on"]))])
    T["seg"] = table(["Setting", "trained in the backbone", "new head", "test IoU (2 unseen photos)", "train IoU", "ImageNet, adapter on", "adapter off", "minutes"],
                     [[k, f"{v['trainable_backbone']:,}", f"{v['trainable_head']:,}", f"<b>{pc(v['test_iou'])}</b>", pc(v["train_iou"]),
                       pc(v["imagenet_on"]) if "imagenet_on" in v else "&ndash;", pc(v["imagenet_off"]) if "imagenet_off" in v else "&ndash;",
                       f"{v['minutes']:.1f}"] for k, v in sr.items()])
    import base64
    page = page.replace("@@FIG:seg@@", "data:image/png;base64," + base64.b64encode(open(os.path.join(ROOT, "runs", "segment_masks.png"), "rb").read()).decode())
    DS = json.load(open(os.path.join(ROOT, "runs", "detect_segment.json")))
    dr = DS["runs"]
    df, dl, d3, dfu = (dr[k] for k in ("frozen backbone + 2 heads", "LoRA r=16 + 2 heads", "LoRA r=16 + 2 heads + keep the old skill", "full fine-tune + 2 heads"))
    x.update(ds_train_people=DS["train_people"], ds_test_people=DS["test_people"], ds_frozen_ap=df["ap50"], ds_frozen_iou=df["mask_iou"],
             ds_lora_ap=dl["ap50"], ds_lora_recall=dl["recall_at_0.3"], ds_lora_iou=dl["mask_iou"], ds_full_ap=dfu["ap50"],
             ds_full_imnet=dfu["imagenet_on"], ds_lora_off=dl["imagenet_off"], ds_three_imnet=d3["imagenet_on"], ds_three_ap=d3["ap50"])
    T["detseg"] = table(["One forward pass", "trained in the backbone", "box AP @ IoU 0.5", "people found (score &ge; 0.3)", "mask IoU", "ImageNet, same pass", "adapter off"],
                        [[k, f"{v['trainable_backbone']:,}", f"<b>{pc(v['ap50'])}</b>", f"{pc(v['recall_at_0.3'])}", pc(v["mask_iou"]), f"{v['imagenet_on']:.2%}",
                          f"{v['imagenet_off']:.2%}" if "imagenet_off" in v else "&ndash;"] for k, v in dr.items()])
    page = page.replace("@@FIG:detseg@@", "data:image/png;base64," + base64.b64encode(open(os.path.join(ROOT, "runs", "detect_segment.png"), "rb").read()).decode())
    ds_src = open(os.path.join(HERE, "detect_segment.py")).read()
    # ---- three seeds per setting (detect_segment.py seeds): mean, spread, and sentences chosen from the numbers
    SS = json.load(open(os.path.join(ROOT, "runs", "detect_segment_seeds.json")))
    by = {}
    for v in SS["runs"].values():
        by.setdefault(v["setting"], []).append(v)
    def ms(k, f):
        a = np.array([r[f] for r in by[k]])
        return a.mean(), a.std(ddof=1) if len(a) > 1 else 0.0, a.min(), a.max()
    rows = []
    for k in by:
        ap, iu, im = ms(k, "ap50"), ms(k, "mask_iou"), ms(k, "imagenet_on")
        off = f"{ms(k, 'imagenet_off')[0]:.2%}" if "imagenet_off" in by[k][0] else "&ndash;"
        rows.append([k, f"<b>{ap[0]:.1%}</b> &plusmn; {ap[1]:.1%}", f"{ap[2]:.1%}&ndash;{ap[3]:.1%}", f"{iu[0]:.1%} &plusmn; {iu[1]:.1%}",
                     f"{im[0]:.2%}", off])
    T["detseg_seeds"] = table([f"Mean of {SS['seeds']} seeds", "box AP @ 0.5", "range", "mask IoU", "ImageNet, same pass", "adapter off"], rows)
    K16, K3, K64, K25 = "LoRA r=16 + 2 heads", "LoRA r=16 + 2 heads + keep the old skill", "LoRA r=64 + 2 heads + keep the old skill", "LoRA r=16 + 2 heads + keep the old skill (weight 0.25)"
    m = {k: (ms(k, "ap50"), ms(k, "imagenet_on"), ms(k, "mask_iou")) for k in (K16, K3, K64, K25, "frozen backbone + 2 heads", "full fine-tune + 2 heads")}
    def z(a, b):          # the gap between two settings' mean box AP, in standard errors of that gap
        n = SS["seeds"]
        return (m[a][0][0] - m[b][0][0]) / max(1e-9, ((m[a][0][1] ** 2 + m[b][0][1] ** 2) / n) ** 0.5)

    def better(a, b):     # about 95% confidence: the gap is more than two standard errors
        return z(a, b) >= 2
    def say(k, label):
        gap, zz = 100 * (m[k][0][0] - m[K3][0][0]), z(k, K3)
        if zz >= 3:
            verdict = f"box AP {m[k][0][0]:.1%} against {m[K3][0][0]:.1%}, {gap:+.1f} points ({zz:.1f} standard errors): <strong>a clear gain</strong>"
        elif zz >= 2:
            verdict = f"box AP {m[k][0][0]:.1%} against {m[K3][0][0]:.1%}, {gap:+.1f} points ({zz:.1f} standard errors): <strong>a real gain, but a borderline one</strong>, and its own runs still range from {m[k][0][2]:.1%} to {m[k][0][3]:.1%}"
        elif gap > 0:
            verdict = f"box AP {m[k][0][0]:.1%} against {m[K3][0][0]:.1%}, {gap:+.1f} points ({zz:.1f} standard errors): <strong>within the noise</strong>, not a reliable gain"
        else:
            verdict = f"box AP {m[k][0][0]:.1%} against {m[K3][0][0]:.1%}: no gain"
        return f"{label}: {verdict}. Masks {m[k][2][0]:.1%}, ImageNet in the same pass {m[k][1][0]:.2%}."
    def word(k):
        zz = z(k, K3)
        return "helps clearly" if zz >= 3 else "helps, but only borderline" if zz >= 2 else "does not help reliably"
    w64, w25 = word(K64), word(K25)
    head = (f"Neither remedy tried below, more rank or a gentler pull, {w64.replace('does not help', 'helps')}" if w64 == w25 == "does not help reliably"
            else f"Of the two remedies tried below, more rank {w64} and a gentler pull {w25}")
    x["seeds_remedy_summary"] = head + "; with a budget this small, one adapter per task, switched, is still the most reliable choice."
    x["seeds_stability"] = (f"Masks barely move from seed to seed (LoRA {m[K16][2][0]:.1%} &plusmn; {m[K16][2][1]:.1%}); boxes move a lot "
                            f"(LoRA from {m[K16][0][2]:.1%} to {m[K16][0][3]:.1%} with the same recipe). With {DS['train_people']} training people, "
                            "finding each person is the fragile task: the run's random start decides much of the result, which is why one run "
                            "is not enough to compare detection settings.")
    words = {3: "three", 4: "four", 5: "five", 6: "six", 8: "eight", 10: "ten"}
    x.update(seeds_word=words.get(SS["seeds"], str(SS["seeds"])), seeds_Word=words.get(SS["seeds"], str(SS["seeds"])).capitalize())
    x.update(seeds_n=SS["seeds"], seeds_r64=say(K64, "<strong>A bigger adapter (rank 64)</strong>"),
             seeds_w25=say(K25, "<strong>A gentler pull toward the old skill (distillation weight 0.25)</strong>"),
             seeds_lora_vs_full=(f"LoRA stays clearly ahead of the full fine-tune ({m['full fine-tune + 2 heads'][0][0]:.1%})" if better(K16, "full fine-tune + 2 heads") else
                                 f"The full fine-tune reaches {m['full fine-tune + 2 heads'][0][0]:.1%} &plusmn; {m['full fine-tune + 2 heads'][0][1]:.1%}: a gap of {z(K16, 'full fine-tune + 2 heads'):.1f} standard errors, so on boxes LoRA and the full fine-tune are a tie, not a LoRA win as the single run suggested. The difference that does hold is the old skill: {m[K16][1][0]:.2%} with the adapter on and exactly the original with it off, against {m['full fine-tune + 2 heads'][1][0]:.2%} after the full fine-tune"),
             seeds_three_ap=m[K3][0][0],
             seeds_lora_ap=m[K16][0][0], seeds_lora_sd=m[K16][0][1], seeds_full_ap=m["full fine-tune + 2 heads"][0][0],
             seeds_frozen_ap=m["frozen backbone + 2 heads"][0][0], seeds_best_three=max((K3, K64, K25), key=lambda k: m[k][0][0]),
             seeds_best_three_ap=max(m[k][0][0] for k in (K3, K64, K25)))
    seg_src = open(os.path.join(HERE, "segment.py")).read()

    def seg_code(m, src_text=None, fname="segment.py"):
        name = m.group(1)
        src_text = src_text or seg_src
        mm = re.search(rf"^(class|def) {name}\b.*?(?=^\S)", src_text, re.S | re.M)
        text = mm.group(0).rstrip()
        start = src_text[:mm.start()].count("\n") + 1
        return (f'<figure class="code"><figcaption><span class="file">{fname}</span><span class="lines">lines {start}&ndash;{start + text.count(chr(10))}</span>'
                f'<span class="unit">{name}</span><button class="copy" type="button">Copy</button></figcaption>'
                f'<pre><code class="language-python">{html.escape(text, quote=False)}</code></pre></figure>')
    page = re.sub(r"@@SEGCODE:(\w+)@@", seg_code, page)
    page = re.sub(r"@@DSCODE:(\w+)@@", lambda m: seg_code(m, ds_src, "detect_segment.py"), page)
    # merge.py: "# %% [m:name]" blocks, shown as code figures (@@MCODE:name@@) and as the merge widget's per-method code
    mg_src = open(os.path.join(HERE, "merge.py")).read()
    mg_blocks = {}
    for mm in re.finditer(r"^# %% \[m:(\w+)\]\n(.*?)(?=^# %% |\Z)", mg_src, re.S | re.M):
        mg_blocks[mm.group(1)] = (mg_src[:mm.start()].count("\n") + 2, mm.group(2).strip("\n"))

    def mg_code(m):
        start, text = mg_blocks[m.group(1)]
        return (f'<figure class="code"><figcaption><span class="file">merge.py</span><span class="lines">lines {start}&ndash;{start + text.count(chr(10))}</span>'
                f'<span class="unit">{m.group(1)}</span><button class="copy" type="button">Copy</button></figcaption>'
                f'<pre><code class="language-python">{html.escape(text, quote=False)}</code></pre></figure>')
    page = re.sub(r"@@MCODE:(\w+)@@", mg_code, page)
    page = page.replace("@@MERGECODE@@", "".join(
        f'<template id="mg-code-{k}" data-lines="{mg_blocks[k][0]}">{html.escape(mg_blocks[k][1], quote=False)}</template>'
        for k in ("lora", "rslora", "dora", "pissa", "loraplus")))
    for k, v in T.items():
        page = page.replace(f"@@TABLE:{k}@@", v)

    def fmt(m):
        k, f = m.group(1), m.group(2)
        assert k in x, f"missing number {k}"
        return format(x[k], f) if f else str(x[k])
    page = re.sub(r"\{\{x:([^}|]+)(?:\|([^}]+))?\}\}", fmt, page)
    page = page.replace("@@FULL_SOURCE@@", html.escape(src, quote=False)).replace("@@TOTAL_LINES@@", str(total))
    left = re.findall(r"@@[\w:]+@@|\{\{x:[^}]+\}\}", page)
    assert not left, left

    book = open(os.path.join(BOOK_DIR, "book_template.html")).read()
    style = book[book.index("<style>") + 7: book.index("</style>")]
    style += (".slider{font-family:var(--f-ui);font-size:13px;color:var(--ink-2);display:inline-flex;align-items:center;gap:8px}"
              ".slider input{width:180px;accent-color:var(--accent)}"
              ".bar{display:grid;grid-template-columns:120px 1fr 90px;gap:10px;align-items:center;font-family:var(--f-ui);font-size:13px;margin:6px 0}"
              ".bar .t{height:16px;border-radius:4px;background:var(--rule);overflow:hidden}.bar .t i{display:block;height:100%;border-radius:4px}"
              ".sample{font-family:var(--f-mono);font-size:13px;white-space:pre-wrap;background:var(--code-bg);color:var(--code-fg);border-radius:10px;padding:14px 16px;margin:8px 0 18px;max-width:760px}"
              ".lz-row{display:flex;flex-wrap:wrap;align-items:center;gap:10px 12px;margin:12px 0}"
              ".lz-hm{display:inline-flex;flex-direction:column;align-items:center;gap:4px}.lz-hm svg{display:block;max-width:100%;height:auto}"
              ".lz-cap{font-family:var(--f-ui);font-size:11.5px;color:var(--ink-3);text-align:center;max-width:200px;line-height:1.3}"
              ".lz-op{font-family:var(--f-mono);font-size:15px;color:var(--ink-3)}"
              ".lz-cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px;margin:12px 0}"
              ".lz-card{border:1px solid var(--rule);border-top:3px solid;border-radius:10px;padding:10px;background:var(--sheet);display:flex;flex-direction:column;gap:6px;font-family:var(--f-ui);font-size:12px;color:var(--ink-2)}"
              ".lz-ct{font-family:var(--f-display);font-weight:700;font-size:16px}.lz-cs{min-height:30px;line-height:1.35}.lz-stat b,.lz-extra b{color:var(--ink)}.lz-stat .o{color:var(--warn)}"
              ".lz-btns{display:inline-flex;gap:6px}.lz-btns button{font:inherit;font-size:13px;padding:6px 12px;border:1px solid var(--rule);border-radius:8px;background:var(--sheet);color:var(--ink);cursor:pointer}"
              ".lz-btns button:first-child{background:var(--accent);color:var(--sheet);border-color:var(--accent)}"
              ".lz-tip{position:fixed;z-index:50;display:none;max-width:340px;pointer-events:none;background:var(--sheet);color:var(--ink);border:1px solid var(--ink-3);border-radius:10px;padding:10px 12px;font-family:var(--f-ui);font-size:12.5px;line-height:1.45;box-shadow:0 6px 24px rgba(0,0,0,.25)}"
              ".lz-tip b{color:var(--ink)}.lz-tip i{color:var(--ink-3)}"
              ".lz-say{box-sizing:border-box;margin:12px 0 4px;padding:12px 14px;border-left:4px solid var(--accent);background:var(--accent-soft);border-radius:8px;font-family:var(--f-ui);font-size:14px;line-height:1.5;color:var(--ink)}"
              ".lz-dim{color:var(--ink-2);font-size:12.5px}.lz-ct{cursor:help}.lz-cap{cursor:help}"
              ".lz-analogy{background:var(--new-soft);border:1px solid var(--rule);border-radius:12px;padding:16px 20px;margin:14px 0 18px}"
              ".lz-analogy h3{margin-top:0}.lz-analogy li{margin:8px 0}"
              ".lz-fig{margin:18px 0 22px}.lz-fig figcaption{font-family:var(--f-ui);font-size:13px;color:var(--ink-3);max-width:760px;margin-top:6px}"
              ".lz-math{white-space:normal;overflow:visible;display:flex;flex-direction:column;gap:8px;padding:14px 18px}"
              ".lz-ml{display:flex;flex-wrap:wrap;gap:6px 28px;align-items:baseline}.lz-ml.lz-big{display:block;font-size:20px}"
              ".lz-time{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.lz-time input{flex:1;min-width:180px;accent-color:var(--accent)}"
              ".lz-btns button:disabled{opacity:.4;cursor:default}"
              ".lz-eq{background:var(--sheet);border:1px solid var(--rule);border-radius:8px;padding:14px 18px;margin:12px 0 18px;font-family:var(--f-mono);font-size:15px;display:flex;flex-direction:column;gap:14px}"
              ".lz-eqrow{display:flex;flex-wrap:wrap;align-items:center;gap:10px}.lz-lab{white-space:nowrap}"
              ".lz-mat{display:inline-grid;gap:2px 14px;padding:4px 10px;border-left:2px solid var(--ink-2);border-right:2px solid var(--ink-2);border-radius:6px;text-align:right}"
              ".lz-mat span{min-width:1ch}.lz-mat.b{color:var(--accent)}.lz-mat.a{color:var(--new)}"
              ".lz-note{font-family:var(--f-ui);font-size:13px;color:var(--ink-2);margin-left:8px}.ta{color:var(--new);font-weight:600}.tb{color:var(--accent);font-weight:600}"
              ".slider b{display:inline-block;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}"
              "#rk-s1v,#rk-s2v{min-width:4ch}#rk-thv{min-width:4.6ch}#sc-av{min-width:2.2ch}#st-tv{min-width:3.2ch}#pm-rv{min-width:3.2ch}"
              ".lz-info{margin-left:8px;width:20px;height:20px;border-radius:50%;border:1.5px solid currentColor;background:transparent;color:inherit;font:italic 700 12px/1 Georgia,serif;cursor:pointer;vertical-align:3px;padding:0}"
              ".lz-info:hover,.lz-info:focus-visible{background:var(--accent-soft);outline:none}"
              ".lz-tt{font-family:var(--f-display);font-weight:700;font-size:14px;margin-bottom:6px}"
              ".lz-tr{display:grid;grid-template-columns:88px 1fr;gap:8px;padding:4px 0;border-top:1px solid var(--rule)}.lz-tr span:first-child{color:var(--ink-3);font-weight:600}"
              ".lz-tip{max-width:380px}"
              ".lz-extra2{font-family:var(--f-ui);font-size:13.5px;color:var(--ink-2);margin:6px 0 4px;padding:10px 12px;border:1px dashed var(--rule);border-radius:8px}.lz-extra2 b{color:var(--ink)}"
              ".lz-kinds button{font-weight:600;font-family:var(--f-ui)}.lz-go{align-self:flex-start;margin:4px 0 0}"
              ".lz-mini{border-collapse:collapse;font-family:var(--f-mono);font-size:13px}.lz-mini th,.lz-mini td{padding:3px 10px;border-bottom:1px solid var(--rule);text-align:right}.lz-mini td:first-child,.lz-mini th:first-child{text-align:left;color:var(--ink-2)}"
              ".lz-wesay{min-height:7.5em}#rk-vctrl{align-items:center;gap:12px;flex-wrap:wrap}"
              "#rk-tv{min-width:3.2ch}"
              ".lz-mat{font-variant-numeric:tabular-nums}.lz-mat.g{color:var(--ink-2)}.lz-mat.m{color:var(--old)}.lz-mat.p{color:var(--warn)}"
              ".ts{color:var(--t-kw);font-weight:600}.tm{color:var(--old);font-weight:600}.tp{color:var(--warn);font-weight:600}.tw{color:var(--ink-2);font-weight:600}"
              "#we-eq{border-left:4px solid var(--vc,var(--accent))}"
              ":root{--lz-v:#0e7c8a}@media (prefers-color-scheme: dark){:root:not([data-theme=light]){--lz-v:#5fd0e0}}:root[data-theme=dark]{--lz-v:#5fd0e0}"
              ".lz-mat.v{color:var(--lz-v)}.tv{color:var(--lz-v);font-weight:600}"
              ".lz-mat.n{color:var(--ink);font-weight:700;border-color:var(--vc,var(--accent));border-width:3px}.tn{color:var(--ink);font-weight:700;text-decoration:underline 2px var(--vc,var(--accent));text-underline-offset:3px}"
              ".lz-mat.w{font-weight:700;color:var(--ink);background:color-mix(in srgb, var(--vc,var(--accent)) 14%, transparent)}.td{color:var(--ink);font-weight:700;background:color-mix(in srgb, var(--vc,var(--accent)) 18%, transparent);border-radius:4px;padding:0 3px}"
              ".lz-diff{font-family:var(--f-ui);font-size:13.5px;color:var(--ink-2);display:flex;align-items:center;gap:8px}.lz-diff b{color:var(--ink)}"
              ".lz-dot{width:10px;height:10px;border-radius:50%;background:var(--vc,var(--accent));flex:none}"
              ".lz-legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-family:var(--f-ui);font-size:12px;border-top:1px solid var(--rule);padding-top:10px}"
              ".cf-body{background:var(--code-bg);padding:10px 0;overflow-x:auto;font-family:var(--f-mono);font-size:13px;line-height:1.55}"
              ".cf-ln{display:flex;gap:14px;padding:0 14px;opacity:.55;white-space:pre}.cf-ln.k{opacity:1;background:color-mix(in srgb, var(--vc,var(--accent)) 16%, transparent);box-shadow:inset 3px 0 0 var(--vc,var(--accent))}"
              ".cf-no{color:var(--ink-3);min-width:3ch;text-align:right;user-select:none}.cf-c{background:none;padding:0;color:var(--code-fg);font:inherit}"
              ".cf-gap{padding:0 14px 0 calc(14px + 3ch + 14px);color:var(--ink-3)}"
              ".cf-use{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:baseline;margin:10px 0 4px;font-family:var(--f-ui);font-size:13.5px;color:var(--ink-2)}.cf-use code{font-family:var(--f-mono);font-size:13px;background:var(--code-bg);padding:3px 8px;border-radius:6px;color:var(--ink)}"
              "#w-code .lz-diff{margin-bottom:10px}"
              ".cf-tog{margin-left:auto;font:inherit;font-family:var(--f-ui);font-size:12px;padding:2px 9px;border:1px solid var(--rule);border-radius:99px;background:transparent;color:var(--ink-2);cursor:pointer}.cf-tog:hover{border-color:var(--accent);color:var(--accent)}"
              "#cls-wrap figure.code{border-left:4px solid var(--vc,var(--accent))}"
              ".nbimg{max-width:900px;margin:14px 0 24px;background:#fff;border:1px solid var(--rule);border-radius:10px;padding:8px}.nbimg img{display:block;width:100%;height:auto}"
              ".toc-tog{display:none}"
              "@media (min-width:1001px){"
              ".toc-tog{display:flex;align-items:center;justify-content:center;position:fixed;z-index:30;top:calc(12px + env(safe-area-inset-top,0px));left:max(12px, env(safe-area-inset-left,0px));width:36px;height:36px;padding:0;border:1px solid var(--rule);border-radius:9px;background:var(--sheet);color:var(--ink-2);cursor:pointer;box-shadow:0 1px 3px rgba(0,0,0,.08)}"
              ".toc-tog:hover{border-color:var(--accent);color:var(--accent)}.toc-tog .tt-arrow{transition:transform .25s;transform-origin:12.5px 10px}"
              ".shell{transition:grid-template-columns .25s ease, gap .25s ease, padding .25s ease}nav.toc{padding-top:60px;transition:opacity .2s ease}"
              "body.toc-off .shell{grid-template-columns:0px minmax(0,1fr);gap:0;padding-left:44px}"
              "body.toc-off nav.toc{opacity:0;visibility:hidden;overflow:hidden}"
              "body.toc-off .toc-tog .tt-arrow{transform:scaleX(-1)}}"
                            "body.toc-off .shell{max-width:1480px}"
              # every block fills the text area, with the menu shown or hidden
              "main .col,main .wide,main figure.code,main .tablewrap,main details.full,main .roadmap,main figure.nbimg,main .sample,main figcaption,main p.lede{max-width:none}"
              "main svg[width=\"700\"],main svg[width=\"760\"]{width:100%;max-width:none!important;height:auto}"
              "@media (prefers-reduced-motion: reduce){.shell,nav.toc,.toc-tog .tt-arrow{transition:none}}"
              ".sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}"
              ".lz-symt td:first-child{white-space:nowrap}"
              ".lz-which td{font-size:13.5px;vertical-align:top}.lz-which td:first-child{white-space:nowrap}.lz-which tr.on td{background:color-mix(in srgb, var(--accent) 12%, transparent)}"
              ".lz-ex li{margin:10px 0}.lz-ex b{font-family:var(--f-display)}.tl{color:var(--accent)}.tr{color:var(--new)}.td2{color:var(--old)}.tx{color:var(--ink-2)}"
              ".lz-qs{display:grid;gap:10px;margin:10px 0}.lz-q{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;font-family:var(--f-ui);font-size:14px}.lz-q span{flex:1;min-width:240px}"
              ".lz-pick{margin-top:12px;padding:12px 14px;border-left:4px solid var(--accent);background:var(--accent-soft);border-radius:8px;font-family:var(--f-ui);font-size:14px;line-height:1.55}"
              ".lz-pick code{font-family:var(--f-mono);font-size:13px;background:var(--code-bg);padding:2px 6px;border-radius:5px}"
              ".lz-box{display:flex;align-items:center;justify-content:center}"
              ".lz-row#st-mats,.lz-row#st-layer{align-items:flex-start}.lz-op{display:flex;align-items:center}"
              ".lz-sym{cursor:help;border-bottom:1px dotted var(--ink-3);border-radius:3px;padding:0 2px}.lz-sym.on,.lz-sym:hover{background:var(--accent-soft);color:var(--accent)}"
              ".lz-hint{font-family:var(--f-ui);font-size:13px;color:var(--ink-3);margin-top:-6px}"
              ".lz-try{margin:8px 0;padding:4px 6px;border-radius:6px}.lz-try:hover{background:var(--accent-soft)}"
              ".lz-trybtn{margin-left:8px;font:inherit;font-family:var(--f-ui);font-size:12px;padding:2px 9px;border:1px solid var(--accent);border-radius:99px;background:var(--sheet);color:var(--accent);cursor:pointer;white-space:nowrap}"
              ".lz-trybtn:hover{background:var(--accent);color:var(--sheet)}"
              ".lz-glow{outline:3px solid var(--warn)!important;outline-offset:3px;border-radius:8px;transition:outline-color .2s}"
              ".sample b{display:block;font-family:var(--f-ui);font-size:12px;color:var(--ink-3);margin-bottom:6px;font-weight:600}")
    head = ('<!doctype html>\n<meta charset="utf-8">\n<title>LoRA: Reparameterized Fine-Tuning</title>\n<meta name="claude:viewport-fit-sides" content="cover">\n'
            '<link rel="preconnect" href="https://fonts.googleapis.com">\n<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
            '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800'
            '&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&family=JetBrains+Mono:wght@400;600&display=swap">\n'
            f"<style>{style}</style>\n")
    script = (open(os.path.join(ROOT, "lora_script.js")).read() + "\n" + open(os.path.join(ROOT, "lora_widgets.js")).read()).replace("@@DATA@@", json.dumps(data))
    out = head + page + "\n<script src=\"https://cdnjs.cloudflare.com/ajax/libs/prism/1.29.0/prism.min.js\" data-manual></script>\n" \
        "<script src=\"https://cdnjs.cloudflare.com/ajax/libs/prism/1.29.0/components/prism-python.min.js\"></script>\n<script>\n" + script + "\n</script>\n"
    open(os.path.join(ROOT, "lora_book.html"), "w").write(out)
    print(f"wrote lora_book.html: {len(out) / 1e3:.0f} KB, {len(units)} code units, {total} lines")


if __name__ == "__main__":
    main()
