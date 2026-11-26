"""make_single.py - one complete file per method: lora.py with every other method taken out.

  python make_single.py        # writes single/lora_<method>.py and runs each file's own checks

Each output keeps lora.py's structure (layer, inject, merge, saving, LoRA+ groups, rank tools, checks), so everything
the tutorial says about lora.py holds for it; only the branches of the other methods are gone.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"lora": "LoRA", "rslora": "rsLoRA", "dora": "DoRA", "pissa": "PiSSA", "loraplus": "LoRA+"}


def sub(s, a, b, count=1):
    assert s.count(a) == count, f"expected {count} of {a[:60]!r}, found {s.count(a)}"
    return s.replace(a, b)


def make(kind: str) -> str:
    s = open(os.path.join(HERE, "lora.py")).read()
    name, fn = NAMES[kind], f"lora_{kind}.py"
    # ---- header
    s = sub(s, "lora.py - Low-Rank Adaptation (LoRA) from scratch, for any PyTorch model.",
            f"{fn} - {name} only: lora.py with every other method taken out.")
    s = sub(s, "  the LoRA layer -> its variants (rsLoRA, DoRA, PiSSA) -> merging and switching adapters off",
            f"  the {name} layer -> merging and switching adapters off")
    s = sub(s, "  python lora.py check        # run every sanity check on a tiny model (CPU, a few seconds)",
            f"  python {fn} check     # run every sanity check on a tiny model (CPU, a few seconds)")
    # ---- the class docstring and signature
    doc = {"lora": "y = W x + b + s * B A x, s = alpha / r.   W (out x in) and b are frozen; only A (r x in) and B (out x r) train.\n\n"
                   "    B starts at zero, so a fresh adapter changes nothing (Hu et al., 2021).",
           "rslora": "rsLoRA: y = W x + b + s * B A x with s = alpha / sqrt(r) (Kalajdzievski, 2023).   W and b are frozen; only A and B train.\n\n"
                     "    B starts at zero, so a fresh adapter changes nothing. The square root keeps large ranks learning.",
           "dora": "DoRA: each output row of W + s * B A is rescaled to a learned length m (Liu et al., 2024).   W and b are frozen;\n"
                   "    A, B and m train. B starts at zero and m at W's row lengths, so a fresh adapter changes nothing.",
           "pissa": "PiSSA: y = W_res x + b + s * B A x, where A and B start as W's r strongest singular directions and W_res is\n"
                    "    the rest of W (Meng et al., 2024). The output starts unchanged; switching the adapter off gives W_res, not W.",
           "loraplus": "LoRA, trained with LoRA+ (Hayou et al., 2024): the layer is plain LoRA, y = W x + b + (alpha / r) * B A x;\n"
                       "    the optimizer gives B a learning rate b_ratio times A's (param_groups below, b_ratio = 16 by default)."}[kind]
    i = s.index('    """y = W x + b + s * B A x.   W (out x in)')
    j = s.index('"""', i + 7) + 3
    s = s[:i] + f'    """{doc}"""' + s[j:]
    s = sub(s, 'def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0,\n'
               '                 rslora: bool = False, dora: bool = False, init: str = "lora"):',
            "def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0):")
    s = sub(s, "self.scale = alpha / math.sqrt(r) if rslora else alpha / r",
            "self.scale = alpha / math.sqrt(r)" if kind == "rslora" else "self.scale = alpha / r")
    # ---- PiSSA's start
    if kind == "pissa":
        s = sub(s, '        if init == "pissa":\n            self._init_pissa()\n', "        self._init_pissa()\n")
    else:
        s = sub(s, '        if init == "pissa":\n            self._init_pissa()\n', "")
        i = s.index("    @torch.no_grad()\n    def _init_pissa(self):")
        j = s.index("    def delta(self)", i)
        s = s[:i] + s[j:]
    # ---- DoRA's length
    if kind == "dora":
        s = sub(s, "self.m = nn.Parameter(w.detach().norm(dim=1).clone()) if dora else None",
                "self.m = nn.Parameter(w.detach().norm(dim=1).clone())   # one length per output row")
        s = sub(s, "        if self.m is not None:                                # DoRA: direction from W + BA, length from m\n"
                   "            w = w * (self.m / w.norm(dim=1)).unsqueeze(1)",
                "        w = w * (self.m / w.norm(dim=1)).unsqueeze(1)          # direction from W + BA, length from m")
        s = sub(s, "        if self.m is not None:\n            w = self.base.weight + self.scale * (self.B @ self.A)\n"
                   "            g = self.m / w.norm(dim=1).detach()               # norm treated as a constant, as in the DoRA paper\n"
                   "            y = F.linear(self.drop(x), w) * g\n"
                   "            return y + self.base.bias if self.base.bias is not None else y\n"
                   "        return self.base(x) + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scale",
                "        w = self.base.weight + self.scale * (self.B @ self.A)\n"
                "        g = self.m / w.norm(dim=1).detach()                   # norm treated as a constant, as in the DoRA paper\n"
                "        y = F.linear(self.drop(x), w) * g\n"
                "        return y + self.base.bias if self.base.bias is not None else y")
        s = sub(s, '        kind = "DoRA" if self.m is not None else "LoRA"\n        return f"{kind} r=', '        return f"DoRA r=')
    else:
        s = sub(s, "        self.m = nn.Parameter(w.detach().norm(dim=1).clone()) if dora else None\n", "")
        s = sub(s, "        if self.m is not None:                                # DoRA: direction from W + BA, length from m\n"
                   "            w = w * (self.m / w.norm(dim=1)).unsqueeze(1)\n", "")
        s = sub(s, "        if self.m is not None:\n            w = self.base.weight + self.scale * (self.B @ self.A)\n"
                   "            g = self.m / w.norm(dim=1).detach()               # norm treated as a constant, as in the DoRA paper\n"
                   "            y = F.linear(self.drop(x), w) * g\n"
                   "            return y + self.base.bias if self.base.bias is not None else y\n", "")
        s = sub(s, '        kind = "DoRA" if self.m is not None else "LoRA"\n        return f"{kind} r=', f'        return f"{name} r=')
    s = sub(s, "A, B (and DoRA m)", "A, B and m" if kind == "dora" else "A and B")
    # ---- LoRA+ makes 16 the default
    if kind == "loraplus":
        s = sub(s, "def param_groups(model: nn.Module, lr: float, weight_decay: float = 0.0, b_ratio: float = 1.0)",
                "def param_groups(model: nn.Module, lr: float, weight_decay: float = 0.0, b_ratio: float = 16.0)")
    # ---- checks: only this method
    s = sub(s, '    for kw in ({}, {"dora": True}, {"init": "pissa"}):', "    for kw in ({},):")
    s = sub(s, '        out[kw.get("init", "dora" if kw else "lora")] = (m(x) - before).abs().max().item()',
            f'        out["{kind}"] = (m(x) - before).abs().max().item()')
    s = sub(s, '    """B = 0: wrapping changes nothing until the first update (PiSSA: changes nothing at all, by construction)."""',
            '    """Wrapping a layer changes nothing until the first update."""')
    s = sub(s, '    for kw in ({}, {"dora": True}):', "    for kw in ({},):")
    s = sub(s, '        out["dora" if kw else "lora"] = max(', f'        out["{kind}"] = max(')
    if kind == "dora":
        s = sub(s, '    names = [n for n, p in m.named_parameters() if p.requires_grad]\n'
                   '    assert names and all(n.endswith((".A", ".B")) for n in names), names\n'
                   "    c = count(m)\n"
                   '    return f"{c[\'trainable\']} of {c[\'total\']} parameters train, all in A or B"',
                '    names = [n for n, p in m.named_parameters() if p.requires_grad]\n'
                '    assert names and all(n.endswith((".A", ".B", ".m")) for n in names), names\n'
                "    c = count(m)\n"
                '    return f"{c[\'trainable\']} of {c[\'total\']} parameters train, all in A, B or m"')
        s = sub(s, "    ranks = [int(torch.linalg.matrix_rank(a.delta().detach())) for a in adapters(m)]",
                "    ranks = [int(torch.linalg.matrix_rank((a.B @ a.A).detach())) for a in adapters(m)]   # B A; m rescales rows on top")
        s = sub(s, '    return f"rank of every learned change <= r = 4: {ranks}"', '    return f"rank of every learned B A <= r = 4: {ranks}"')
    if kind == "pissa":
        s = sub(s, '    assert changed > 1e-2 and off == 0.0, (changed, off)\n'
                   '    return f"after training the output moved by {changed:.2f}; adapters off: {off:.0e}, the base model exactly"',
                '    assert changed > 1e-2 and off > 1e-2, (changed, off)               # PiSSA edited the frozen weight\n'
                '    return f"after training the output moved by {changed:.2f}; adapters off: still {off:.2f} away (W_res, not W)"')
        s = sub(s, "def check_disable_restores_base():", "def check_off_is_residual():")
        s = sub(s, "check_merge_exact, check_disable_restores_base,", "check_merge_exact, check_off_is_residual,")
    cls = {"rslora": "RSLoRALinear", "dora": "DoRALinear", "pissa": "PiSSALinear"}.get(kind, "LoRALinear")
    s = s.replace("LoRALinear", cls)                    # the class and every reference to it (inject, adapters, ...)
    for flag in ("rslora", "dora=", "init=", "if dora", "if rslora"):
        assert flag not in s.split("# %% [ch:checks]")[0].split("# %% [ch:layer]")[1].split("# %% [ch:inject]")[0], (kind, flag)
    return s


def main():
    os.makedirs(os.path.join(HERE, "single"), exist_ok=True)
    for k in NAMES:
        path = os.path.join(HERE, "single", f"lora_{k}.py")
        open(path, "w").write(make(k))
        r = subprocess.run([sys.executable, path, "check"], capture_output=True, text=True, cwd=os.path.join(HERE, "single"))
        assert r.returncode == 0 and r.stdout.count("PASS") == 6, (k, r.stdout, r.stderr[-2000:])
        print(f"single/lora_{k}.py: {open(path).read().count(chr(10)) + 1} lines, 6 checks pass")


if __name__ == "__main__":
    main()
