"""variants.py - each method of lora.py as its own small, copy-ready class.

lora.py keeps all five methods in one class with flags; these are the same maths, one method per class, so you can copy
only the one you need. `python variants.py` checks that each one gives exactly the outputs of lora.py's LoRALinear.
"""
# %% [v:lora]
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """LoRA: y = W x + b + (alpha / r) * B A x. W and b are frozen; A starts random, B starts at zero."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        w = base.weight
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=w.device, dtype=w.dtype))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=w.device, dtype=w.dtype))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        """One ordinary nn.Linear with W + s*B*A inside: the same outputs, no extra cost."""
        lin = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        lin.weight.copy_(self.base.weight + self.scale * self.B @ self.A)
        if self.base.bias is not None:
            lin.bias.copy_(self.base.bias)
        return lin.to(self.base.weight.device)


# %% [v:rslora]
import math

import torch
import torch.nn as nn


class RSLoRALinear(nn.Module):
    """rsLoRA: exactly LoRA, but the scale is alpha / sqrt(r), so large ranks keep learning."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        w = base.weight
        self.scale = alpha / math.sqrt(r)                      # the one line that differs from LoRA
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=w.device, dtype=w.dtype))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=w.device, dtype=w.dtype))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale


# %% [v:dora]
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoRALinear(nn.Module):
    """DoRA: every output row of W + s*B*A is rescaled to a learned length m (one number per row)."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        w = base.weight
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=w.device, dtype=w.dtype))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=w.device, dtype=w.dtype))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.m = nn.Parameter(w.detach().norm(dim=1).clone())   # starts at each row's length: no change at first

    def forward(self, x):
        w = self.base.weight + self.scale * (self.B @ self.A)
        g = self.m / w.norm(dim=1).detach()                    # length / current length, per row
        y = F.linear(x, w) * g
        return y + self.base.bias if self.base.bias is not None else y


# %% [v:pissa]
import torch
import torch.nn as nn


class PiSSALinear(nn.Module):
    """PiSSA: A and B start as W's r strongest singular directions; the frozen weight keeps only the rest.
    Note: the frozen weight is edited, so there is no exact 'adapter off' any more."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / r
        with torch.no_grad():
            U, S, Vh = torch.linalg.svd(base.weight.float(), full_matrices=False)
            root = (S[:r] / self.scale).sqrt()
            self.B = nn.Parameter((U[:, :r] * root).to(base.weight.dtype))
            self.A = nn.Parameter((root[:, None] * Vh[:r]).to(base.weight.dtype))
            base.weight.sub_(self.scale * self.B @ self.A)     # W_frozen = W - principal part

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale


# %% [v:loraplus]
import torch

# LoRA+ keeps the LoRALinear layer unchanged and only changes the optimizer:
# the B matrices get a learning rate `ratio` times higher than the A matrices.


def loraplus_optimizer(model: torch.nn.Module, lr: float = 1e-3, ratio: float = 16.0, weight_decay: float = 0.0):
    a, b, other = [], [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (b if name.endswith(".B") else a if name.endswith(".A") else other).append(p)
    groups = [{"params": a, "lr": lr}, {"params": b, "lr": lr * ratio}, {"params": other, "lr": lr}]
    return torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=weight_decay)


# %% [v:check]
def check_against_lora_py():
    """Each class above must give exactly what lora.py's LoRALinear gives with the matching flags."""
    import copy
    import lora as L
    torch.manual_seed(0)
    x = torch.randn(5, 12)
    out = {}
    for name, cls, kw in (("lora", LoRALinear, {}), ("rslora", RSLoRALinear, {"rslora": True}),
                          ("dora", DoRALinear, {"dora": True}), ("pissa", PiSSALinear, {"init": "pissa"})):
        base = nn.Linear(12, 7)
        ref = L.LoRALinear(copy.deepcopy(base), r=3, alpha=6.0, **kw)
        mine = cls(copy.deepcopy(base), r=3, alpha=6.0)
        with torch.no_grad():
            for p in ("A", "B", "m"):                          # same trained numbers in both
                if hasattr(mine, p) and getattr(ref, p, None) is not None:
                    getattr(mine, p).copy_(torch.randn_like(getattr(mine, p)) if name != "pissa" else getattr(ref, p))
                    getattr(ref, p).copy_(getattr(mine, p))
        out[name] = (mine(x) - ref(x)).abs().max().item()
    m = LoRALinear(nn.Linear(12, 7), r=3)
    with torch.no_grad():
        m.B.normal_()
    out["merged"] = (m.merged()(x) - m(x)).abs().max().item()
    opt = loraplus_optimizer(nn.Sequential(m), lr=1e-3, ratio=16)      # in a model, names end in ".A" / ".B"
    out["loraplus_lrs"] = [g["lr"] for g in opt.param_groups]
    assert all(v < 1e-5 for k, v in out.items() if k != "loraplus_lrs"), out
    assert out["loraplus_lrs"] == [1e-3, 16e-3], out
    return out


if __name__ == "__main__":
    print(check_against_lora_py())
