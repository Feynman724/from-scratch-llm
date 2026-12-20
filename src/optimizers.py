"""
Fast BF16 Newton-Schulz Muon + Fused AdamW Hybrid Optimizer.
Follows Keller Jordan / Moonlight / Karpathy nanochat conventions:
- 2D hidden Transformer weight matrices -> Muon (orthogonalized Nesterov momentum
  with Moonlight aspect-ratio scaling sqrt(max(1, rows/cols)) + decoupled weight decay).
- Embeddings, LM head, 1D norms & biases -> Fused AdamW.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Tuple

import torch


def _newton_schulz_5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Quintic Newton-Schulz iteration approximating polar factor U V^T in BF16."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


# Keep eager BF16 cuBLAS matmul for Newton-Schulz: avoids torch.compile
# recompilation stalls across heterogeneous matrix shapes and runs in <0.1ms per layer.
newton_schulz_5 = _newton_schulz_5


class Muon(torch.optim.Optimizer):
    """Muon optimizer for 2D hidden linear layer weights."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]

            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(g)
                u = g.add(buf, alpha=beta) if nesterov else buf
                orth = newton_schulz_5(u, steps=ns_steps)
                # Aspect-ratio scaling from Moonlight / nanochat:
                # keeps RMS update magnitude consistent across rectangular & scaled layers
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth.to(p.dtype), alpha=-lr * scale)
        return loss


class HybridMuonAdamW:
    """Manages a Muon optimizer for hidden 2D matrices + Fused AdamW for the rest."""

    def __init__(
        self,
        model: torch.nn.Module,
        muon_lr: float = 0.02,
        adam_lr: float = 3e-3,
        weight_decay: float = 0.1,
        muon_wd: float = 0.01,
        betas: Tuple[float, float] = (0.9, 0.95),
    ):
        muon_params: List[torch.nn.Parameter] = []
        adam_decay: List[torch.nn.Parameter] = []
        adam_nodecay: List[torch.nn.Parameter] = []

        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_emb_or_head = ("tok_emb" in name) or ("pos_emb" in name) or ("lm_head" in name)
            if p.ndim == 2 and not is_emb_or_head:
                muon_params.append(p)
            elif p.ndim >= 2:
                adam_decay.append(p)
            else:
                adam_nodecay.append(p)

        self.muon = Muon(muon_params, lr=muon_lr, momentum=0.95, nesterov=True, weight_decay=muon_wd)
        self.adam = torch.optim.AdamW(
            [
                {"params": adam_decay, "weight_decay": weight_decay},
                {"params": adam_nodecay, "weight_decay": 0.0},
            ],
            lr=adam_lr,
            betas=betas,
            eps=1e-8,
            fused=torch.cuda.is_available(),
        )
        self.base_lrs = {"muon": muon_lr, "adam": adam_lr}
        self.param_summary = {
            "muon_tensors": len(muon_params),
            "muon_params": sum(p.numel() for p in muon_params),
            "adam_params": sum(p.numel() for p in adam_decay) + sum(p.numel() for p in adam_nodecay),
        }

    def zero_grad(self, set_to_none: bool = True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adam.zero_grad(set_to_none=set_to_none)

    def set_lr_scale(self, scale: float):
        for g in self.muon.param_groups:
            g["lr"] = self.base_lrs["muon"] * scale
        for g in self.adam.param_groups:
            g["lr"] = self.base_lrs["adam"] * scale

    def step(self):
        self.muon.step()
        self.adam.step()

    def state_dict(self) -> Dict:
        return {"muon": self.muon.state_dict(), "adam": self.adam.state_dict()}

    def load_state_dict(self, state: Dict):
        self.muon.load_state_dict(state["muon"])
        self.adam.load_state_dict(state["adam"])


def build_optimizer(
    model: torch.nn.Module,
    optimizer_name: str,
    lr: float,
    muon_lr: float,
    weight_decay: float,
    betas: Tuple[float, float] = (0.9, 0.95),
):
    if optimizer_name == "muon":
        return HybridMuonAdamW(
            model,
            muon_lr=muon_lr,
            adam_lr=lr,
            weight_decay=weight_decay,
            muon_wd=0.01,
            betas=betas,
        )
    elif optimizer_name == "adamw":
        decay, nodecay = [], []
        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if p.ndim >= 2:
                decay.append(p)
            else:
                nodecay.append(p)
        opt = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": weight_decay},
                {"params": nodecay, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=betas,
            eps=1e-8,
            fused=torch.cuda.is_available(),
        )
        return AdamWWrapper(opt, lr)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")


class AdamWWrapper:
    """Uniform LR-scaling interface matching HybridMuonAdamW."""

    def __init__(self, opt: torch.optim.AdamW, base_lr: float):
        self.opt = opt
        self.base_lr = base_lr
        self.param_summary = {
            "muon_tensors": 0,
            "muon_params": 0,
            "adam_params": sum(p.numel() for g in opt.param_groups for p in g["params"]),
        }

    def zero_grad(self, set_to_none: bool = True):
        self.opt.zero_grad(set_to_none=set_to_none)

    def set_lr_scale(self, scale: float):
        for g in self.opt.param_groups:
            g["lr"] = self.base_lr * scale

    def step(self):
        self.opt.step()

    def state_dict(self) -> Dict:
        return self.opt.state_dict()

    def load_state_dict(self, state: Dict):
        self.opt.load_state_dict(state)
