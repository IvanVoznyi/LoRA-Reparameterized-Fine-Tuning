"""merge.py - merging an adapter into the model, method by method (chapter 18).

Merging computes the adapted weight once and stores it as an ordinary nn.Linear: the adapter's A, B (and DoRA's m)
are gone, the model has its original size and speed, and its outputs are the adapted outputs.

The functions read only `layer.base`, `layer.A`, `layer.B`, `layer.scale` and (DoRA) `layer.m`, so they work on
lora.py's LoRALinear and on the copy-ready classes in variants.py alike.

    python merge.py          runs the checks and prints what they measured (needs lora.py next to it)
"""
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# %% [m:as_linear]
def as_linear(base: nn.Linear, weight: torch.Tensor) -> nn.Linear:
    """A plain nn.Linear with the given weight and the original bias (merging never touches the bias)."""
    lin = nn.Linear(base.in_features, base.out_features, bias=base.bias is not None)
    lin = lin.to(device=weight.device, dtype=weight.dtype)
    with torch.no_grad():
        lin.weight.copy_(weight)
        if base.bias is not None:
            lin.bias.copy_(base.bias)
    return lin


# %% [m:lora]
@torch.no_grad()
def merge_lora(layer) -> nn.Linear:
    """LoRA: W' = W + s * B @ A.  s = alpha / r."""
    return as_linear(layer.base, layer.base.weight + layer.scale * layer.B @ layer.A)


@torch.no_grad()
def unmerge_lora(merged: nn.Linear, layer) -> torch.Tensor:
    """The original W back, from the merged weight and the adapter file: W = W' - s * B @ A."""
    return merged.weight - layer.scale * layer.B @ layer.A


# %% [m:rslora]
@torch.no_grad()
def merge_rslora(layer) -> nn.Linear:
    """rsLoRA: the same sum as LoRA. The only difference, s = alpha / sqrt(r), is already inside layer.scale."""
    return as_linear(layer.base, layer.base.weight + layer.scale * layer.B @ layer.A)


@torch.no_grad()
def unmerge_rslora(merged: nn.Linear, layer) -> torch.Tensor:
    return merged.weight - layer.scale * layer.B @ layer.A


# %% [m:dora]
@torch.no_grad()
def merge_dora(layer) -> nn.Linear:
    """DoRA: the direction of each row comes from V = W + s * B @ A, its length from m:
    W' = m * V / ||V||  (row by row). The norm is computed once here, so the detach used in training no longer matters."""
    v = layer.base.weight + layer.scale * layer.B @ layer.A
    return as_linear(layer.base, v * (layer.m / v.norm(dim=1)).unsqueeze(1))


@torch.no_grad()
def unmerge_dora(merged: nn.Linear, layer, original_weight: torch.Tensor) -> torch.Tensor:
    """DoRA's change is a rescaling, not a sum: W' - s * B @ A is NOT W. Keep the original weight (the checkpoint
    you started from) and go back to it."""
    return original_weight.clone()


# %% [m:pissa]
@torch.no_grad()
def merge_pissa(layer) -> nn.Linear:
    """PiSSA: the same sum as LoRA, but layer.base.weight is already the residual W - s * B0 @ A0 (edited at the
    start), so W' = W_res + s * B @ A."""
    return as_linear(layer.base, layer.base.weight + layer.scale * layer.B @ layer.A)


@torch.no_grad()
def pissa_as_lora_delta(layer, B0: torch.Tensor, A0: torch.Tensor) -> torch.Tensor:
    """To ship a PiSSA adapter as a file that applies to the ORIGINAL W (as a LoRA file does), save
    dW = s * (B @ A - B0 @ A0): rank at most 2r. B0, A0 are copies of B and A taken right after inject()."""
    return layer.scale * (layer.B @ layer.A - B0 @ A0)


# %% [m:loraplus]
@torch.no_grad()
def merge_loraplus(layer) -> nn.Linear:
    """LoRA+ only changed the optimizer (B learned faster than A); the layer is plain LoRA, so it merges as LoRA."""
    return as_linear(layer.base, layer.base.weight + layer.scale * layer.B @ layer.A)


@torch.no_grad()
def unmerge_loraplus(merged: nn.Linear, layer) -> torch.Tensor:
    return merged.weight - layer.scale * layer.B @ layer.A


# %% [m:export]
def export_merged(model: nn.Module, merge=None) -> nn.Module:
    """Replace every adapter layer by its merged nn.Linear, in place. Afterwards the model has exactly the original
    modules and state_dict keys, so it loads into the original model class with no LoRA code at all."""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if hasattr(child, "base") and hasattr(child, "A") and hasattr(child, "B"):
                fn = merge or (merge_dora if getattr(child, "m", None) is not None else merge_lora)
                setattr(parent, name, fn(child))
    return model


# %% [m:checks]
def _train(kind: str, steps: int = 50, seed: int = 0):
    """A small trained model per method (lora.py's _tiny model, 3 adapted layers, rank 4)."""
    import lora as L
    torch.manual_seed(seed)
    m = L._tiny()
    x, y = torch.randn(64, 16), torch.randint(0, 4, (64,))
    w0 = {i: m[i].weight.detach().clone() for i in (0, 2, 4)}
    kw = {"rslora": {"rslora": True}, "dora": {"dora": True}, "pissa": {"init": "pissa"}}.get(kind, {})
    ads = L.inject(m, [r"[024]"], r=4, **kw)
    start = [(a.B.detach().clone(), a.A.detach().clone()) for a in ads]
    opt = torch.optim.AdamW(L.param_groups(m, 1e-2, b_ratio=16 if kind == "loraplus" else 1), lr=1e-2)
    for _ in range(steps):
        loss = F.cross_entropy(m(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m, x, ads, w0, start


def measure() -> Dict[str, float]:
    """Every number chapter 18 quotes about merging, measured here."""
    import lora as L
    out = {}
    fns = {"lora": merge_lora, "rslora": merge_rslora, "dora": merge_dora, "pissa": merge_pissa, "loraplus": merge_loraplus}
    for kind, fn in fns.items():
        m, x, ads, w0, start = _train(kind)
        with torch.no_grad():
            y_adapter = m(x)
            n_before = sum(p.numel() for p in m.parameters())
            export_merged(m, fn)
            y_merged = m(x)
        out[f"err_{kind}"] = ((y_adapter - y_merged).abs().max() / y_adapter.abs().max()).item()   # relative: float32 rounding
        out[f"params_before_{kind}"] = n_before
        out[f"params_after_{kind}"] = sum(p.numel() for p in m.parameters())
        assert not any(isinstance(mod, L.LoRALinear) for mod in m.modules())
        assert out[f"err_{kind}"] < 1e-6, (kind, out[f"err_{kind}"])
    out["params_original"] = sum(p.numel() for p in L._tiny().parameters())

    # unmerge by subtraction: exact for LoRA, wrong for DoRA
    for kind in ("lora", "dora"):
        m, x, ads, w0, _ = _train(kind)
        errs = []
        with torch.no_grad():
            for i, a in zip((0, 2, 4), ads):
                merged = (merge_dora if kind == "dora" else merge_lora)(a)
                back = merged.weight - a.scale * a.B @ a.A
                errs.append(((back - w0[i]).norm() / w0[i].norm()).item())
        out[f"subtract_{kind}"] = max(errs)

    # PiSSA: its A, B on the original W are wrong; the converted delta is right
    m, x, ads, w0, start = _train("pissa")
    naive, conv, ranks = [], [], []
    with torch.no_grad():
        for i, a, (B0, A0) in zip((0, 2, 4), ads, start):
            target = a.base.weight + a.scale * a.B @ a.A                 # what the trained PiSSA layer uses
            naive.append(((w0[i] + a.scale * a.B @ a.A - target).norm() / target.norm()).item())
            d = pissa_as_lora_delta(a, B0, A0)
            conv.append(((w0[i] + d - target).norm() / target.norm()).item())
            ranks.append(int(torch.linalg.matrix_rank(d.double(), rtol=1e-5)))
    out["pissa_naive"], out["pissa_converted"], out["pissa_delta_rank"] = max(naive), max(conv), max(ranks)

    # two adapters trained apart, merged together: each one's task suffers
    torch.manual_seed(1)
    tasks = [(torch.randn(48, 16), torch.randint(0, 4, (48,))) for _ in range(2)]
    deltas = []
    for x_, y_ in tasks:
        m = L._tiny()
        ads = L.inject(m, [r"[024]"], r=8)
        opt = torch.optim.AdamW(L.param_groups(m, 1e-2), lr=1e-2)
        for _ in range(300):
            loss = F.cross_entropy(m(x_), y_)
            opt.zero_grad()
            loss.backward()
            opt.step()
        deltas.append([a.delta().detach() for a in ads])

    def acc_with(which):
        m = L._tiny()
        with torch.no_grad():
            for k in which:
                for i, d in zip((0, 2, 4), deltas[k]):
                    m[i].weight.add_(d)
            return [(m(x_).argmax(1) == y_).float().mean().item() for x_, y_ in tasks]
    out["two_alone_1"], out["two_alone_2"] = acc_with([0])[0], acc_with([1])[1]
    out["two_merged_1"], out["two_merged_2"] = acc_with([0, 1])
    out["two_base_1"], out["two_base_2"] = acc_with([])
    return out


if __name__ == "__main__":
    for k, v in measure().items():
        print(f"{k:22s} {v:.3g}" if isinstance(v, float) else f"{k:22s} {v}")
