# %% [ch:setup]
"""
lora_pissa.py - PiSSA only: lora.py with every other method taken out.

One file, in the order the tutorial teaches it:
  the PiSSA layer -> merging and switching adapters off
  -> putting adapters into a model -> saving only the adapter -> LoRA+ learning rates
  -> measuring how low-rank a weight change really is -> sanity checks

Works on any model built from nn.Linear layers: the LLM, the ViT and the hybrid of the three earlier books.

  python lora_pissa.py check     # run every sanity check on a tiny model (CPU, a few seconds)
"""
from __future__ import annotations

import math
import re
import sys
from typing import Dict, Iterable, List

import torch
import torch.nn as nn
import torch.nn.functional as F


# %% [ch:layer]
class PiSSALinear(nn.Module):
    """PiSSA: y = W_res x + b + s * B A x, where A and B start as W's r strongest singular directions and W_res is
    the rest of W (Meng et al., 2024). The output starts unchanged; switching the adapter off gives W_res, not W."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base, self.r = base, r
        for p in base.parameters():
            p.requires_grad_(False)
        w = base.weight
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=w.device, dtype=w.dtype))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=w.device, dtype=w.dtype))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))     # the same start as nn.Linear and the LoRA reference code
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self._init_pissa()
        self.enabled, self.merged, self._w0 = True, False, None

    @torch.no_grad()
    def _init_pissa(self):
        """PiSSA: A and B take the r strongest singular directions of W; the frozen weight keeps the rest.
        W = U S V^T  ->  B A * scale = U_r S_r V_r^T,  W_frozen = W - B A * scale."""
        U, S, Vh = torch.linalg.svd(self.base.weight.float(), full_matrices=False)
        root = (S[:self.r] / self.scale).sqrt()
        self.B.copy_((U[:, :self.r] * root).to(self.B.dtype))
        self.A.copy_((root[:, None] * Vh[:self.r]).to(self.A.dtype))
        self.base.weight.sub_(self.scale * self.B @ self.A)

    def delta(self) -> torch.Tensor:
        """The change this adapter makes to W, as a full (out x in) matrix."""
        return self.adapted_weight() - self.base.weight

    def adapted_weight(self) -> torch.Tensor:
        w = self.base.weight + self.scale * (self.B @ self.A)
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged or not self.enabled:
            return self.base(x)
        return self.base(x) + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scale

    # %% merging: fold the adapter into W for deployment, and take it out again
    @torch.no_grad()
    def merge(self):
        if not self.merged:
            self._w0 = self.base.weight.detach().clone()
            self.base.weight.copy_(self.adapted_weight())
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged:
            self.base.weight.copy_(self._w0)
            self._w0, self.merged = None, False

    def extra_repr(self) -> str:
        return f"PiSSA r={self.r}, scale={self.scale:.3g}, {self.base.in_features}->{self.base.out_features}"


# %% [ch:inject]
def inject(model: nn.Module, targets: Iterable[str], r: int = 8, alpha: float = 16.0, **kw) -> List[PiSSALinear]:
    """Freeze the whole model, then wrap every nn.Linear whose full name matches one of the `targets` regular
    expressions (e.g. r"blocks\\.\\d+\\.attn\\.q") in a PiSSALinear. Returns the new adapters."""
    for p in model.parameters():
        p.requires_grad_(False)
    pats = [re.compile(t) for t in targets]
    hits = []
    for parent_name, parent in list(model.named_modules()):
        for name, child in list(parent.named_children()):
            full = f"{parent_name}.{name}" if parent_name else name
            if isinstance(child, nn.Linear) and any(p.fullmatch(full) for p in pats):
                lora = PiSSALinear(child, r, alpha, **kw)
                setattr(parent, name, lora)
                hits.append(lora)
    assert hits, f"no nn.Linear matched {list(targets)}"
    return hits


def adapters(model: nn.Module) -> List[PiSSALinear]:
    return [m for m in model.modules() if isinstance(m, PiSSALinear)]


def set_enabled(model: nn.Module, on: bool):
    """Switch every adapter on or off. Off, the model is exactly the frozen base model again."""
    for a in adapters(model):
        a.enabled = on


def merge_all(model: nn.Module):
    for a in adapters(model):
        a.merge()


def unmerge_all(model: nn.Module):
    for a in adapters(model):
        a.unmerge()


def count(model: nn.Module) -> Dict[str, int]:
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable": train, "total": total}


# %% [ch:save]
def adapter_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Only what was trained: every A and B, plus any other parameter left trainable, such as a new head.
    This is the whole file you ship per task; the base model is shared."""
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def load_adapter(model: nn.Module, state: Dict[str, torch.Tensor]):
    own = dict(model.named_parameters())
    missing = [n for n in state if n not in own]
    assert not missing, f"adapter has parameters the model does not: {missing[:3]}"
    with torch.no_grad():
        for n, t in state.items():
            own[n].copy_(t.to(own[n].device, own[n].dtype))


def state_bytes(state: Dict[str, torch.Tensor]) -> int:
    return sum(t.numel() * t.element_size() for t in state.values())


# %% [ch:loraplus]
def param_groups(model: nn.Module, lr: float, weight_decay: float = 0.0, b_ratio: float = 1.0) -> List[dict]:
    """AdamW groups for whatever is trainable. b_ratio > 1 is LoRA+ (Hayou et al., 2024): the B matrices learn
    b_ratio times faster than the A matrices, because B starts at zero and has to move further."""
    groups = {"A": [], "B": [], "other": []}
    for n, p in model.named_parameters():
        if p.requires_grad:
            groups["B" if n.endswith(".B") else "A" if n.endswith(".A") else "other"].append(p)
    out = [{"params": groups["A"], "lr": lr, "weight_decay": weight_decay},
           {"params": groups["B"], "lr": lr * b_ratio, "weight_decay": weight_decay},
           {"params": groups["other"], "lr": lr, "weight_decay": weight_decay}]
    return [g for g in out if g["params"]]


# %% [ch:rank]
@torch.no_grad()
def spectrum(delta: torch.Tensor) -> torch.Tensor:
    """Singular values of a weight change, largest first."""
    return torch.linalg.svdvals(delta.float().cpu())


def energy_rank(sv: torch.Tensor, frac: float = 0.9) -> int:
    """How many directions hold `frac` of the change's energy (sum of squared singular values)."""
    e = sv.pow(2).cumsum(0) / sv.pow(2).sum()
    return int((e < frac).sum().item()) + 1


@torch.no_grad()
def best_rank_r_share(delta: torch.Tensor, r: int) -> float:
    """The share of a change's energy that the best possible rank-r matrix can hold (Eckart-Young):
    what a perfect LoRA of rank r could capture of this change."""
    sv = spectrum(delta)
    return (sv[:r].pow(2).sum() / sv.pow(2).sum()).item()


# %% [ch:checks]
def _tiny(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 4))


def check_starts_as_noop():
    """Wrapping a layer changes nothing until the first update."""
    out = {}
    for kw in ({},):
        m = _tiny()
        x = torch.randn(8, 16)
        before = m(x)
        inject(m, [r"[02]"], r=4, **kw)
        out["pissa"] = (m(x) - before).abs().max().item()
    assert all(v < 1e-5 for v in out.values()), out
    return "output change at start: " + ", ".join(f"{k} {v:.0e}" for k, v in out.items())


def _trained(**kw):
    m = _tiny()
    x, y = torch.randn(64, 16), torch.randint(0, 4, (64,))
    base = m(x).detach()
    inject(m, [r"[024]"], r=4, **kw)
    opt = torch.optim.AdamW(param_groups(m, 1e-2), lr=1e-2)
    for _ in range(50):
        loss = F.cross_entropy(m(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m, x, base


def check_only_adapters_train():
    m, _, _ = _trained()
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    assert names and all(n.endswith((".A", ".B")) for n in names), names
    c = count(m)
    return f"{c['trainable']} of {c['total']} parameters train, all in A or B"


def check_merge_exact():
    out = {}
    for kw in ({},):
        m, x, _ = _trained(**kw)
        a = m(x)
        merge_all(m)
        b = m(x)
        unmerge_all(m)
        c = m(x)
        out["pissa"] = max((a - b).abs().max().item(), (a - c).abs().max().item())
    assert all(v < 1e-4 for v in out.values()), out                # float rounding: W + BA is summed in a new order
    return "merged and unmerged outputs match: " + ", ".join(f"{k} {v:.0e}" for k, v in out.items())


def check_off_is_residual():
    m, x, base = _trained()
    changed = (m(x) - base).abs().max().item()
    set_enabled(m, False)
    off = (m(x) - base).abs().max().item()
    assert changed > 1e-2 and off > 1e-2, (changed, off)               # PiSSA edited the frozen weight
    return f"after training the output moved by {changed:.2f}; adapters off: still {off:.2f} away (W_res, not W)"


def check_save_load():
    m, x, _ = _trained()
    st = adapter_state(m)
    fresh = _tiny()
    inject(fresh, [r"[024]"], r=4)
    load_adapter(fresh, st)
    diff = (fresh(x) - m(x)).abs().max().item()
    assert diff < 1e-6, diff
    return f"adapter file of {state_bytes(st):,} bytes reproduces the trained model ({diff:.0e})"


def check_rank_bound():
    m, _, _ = _trained()
    ranks = [int(torch.linalg.matrix_rank(a.delta().detach())) for a in adapters(m)]
    assert all(r <= 4 for r in ranks), ranks
    return f"rank of every learned change <= r = 4: {ranks}"


def run_all_checks():
    for fn in (check_starts_as_noop, check_only_adapters_train, check_merge_exact, check_off_is_residual,
               check_save_load, check_rank_bound):
        print(f"PASS {fn.__name__}: {fn()}")


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        run_all_checks()
    else:
        print(__doc__)
