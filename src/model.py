"""
Pure-PyTorch Modern Frontier LLM (Llama-3 / DeepSeek / nanochat-inspired)
and Parameter-Matched Classic 2019 GPT-2 architecture for controlled ablations
and empirical Scaling Law experiments.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    arch: str = "modern"  # "modern" or "gpt2"
    vocab_size: int = 50304  # GPT-2 50257 padded to multiple of 64
    context_length: int = 1024
    n_layers: int = 12
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 1408
    qk_norm: bool = True
    rope_theta: float = 10000.0
    tie_weights: bool = True
    dropout: float = 0.0
    # Surgical Dissection ("Break-It") ablation switches
    disable_residual: bool = False
    disable_norm: bool = False
    norm_placement: str = "pre"  # "pre" or "post"
    disable_rope: bool = False
    disable_mlp: bool = False
    disable_attn: bool = False
    mlp_act: str = "swiglu"  # "swiglu" or "relu"
    doc_mask: bool = False   # Llama-3 intra-document causal masking across <|endoftext|>
    eos_token_id: int = 50256

    def to_dict(self) -> Dict:
        return asdict(self)


PRESETS: Dict[str, ModelConfig] = {
    # Scaling Ladder Rung 1: ~17.7M total (4.8M non-emb)
    "nano": ModelConfig(
        arch="modern", n_layers=6, d_model=256, n_heads=4, n_kv_heads=4, d_ff=704, qk_norm=True
    ),
    # Scaling Ladder Rung 2: ~35.3M total (15.9M non-emb)
    "micro": ModelConfig(
        arch="modern", n_layers=9, d_model=384, n_heads=6, n_kv_heads=6, d_ff=1024, qk_norm=True
    ),
    # Scaling Ladder Rung 3 + Ablation Base: ~61.2M total (35.4M non-emb)
    "mini": ModelConfig(
        arch="modern", n_layers=12, d_model=512, n_heads=8, n_kv_heads=4, d_ff=1408, qk_norm=True
    ),
    # Parameter-matched Classic 2019 GPT-2: ~60.9M total (34.6M non-emb)
    "mini_gpt2": ModelConfig(
        arch="gpt2", n_layers=11, d_model=512, n_heads=8, n_kv_heads=8, d_ff=2048, qk_norm=False
    ),
    # Flagship Rung 4 (GPT-2 124M parameter-matched, modern GQA + QK-Norm): ~126.7M total (88.1M non-emb)
    "small": ModelConfig(
        arch="modern", n_layers=14, d_model=768, n_heads=12, n_kv_heads=4, d_ff=2048, qk_norm=True
    ),
    # Optional Flagship+ (~185M total, ~133M non-emb)
    "medium_lite": ModelConfig(
        arch="modern", n_layers=16, d_model=896, n_heads=14, n_kv_heads=2, d_ff=2432, qk_norm=True
    ),
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def precompute_rope_cache(
    seq_len: int, head_dim: int, theta: float = 10000.0, device: Optional[torch.device] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    cos = angles.cos()[None, None, :, :]  # (1, 1, T, head_dim/2)
    sin = angles.sin()[None, None, :, :]
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    d = x.shape[-1] // 2
    x1 = x[..., :d]
    x2 = x[..., d:]
    c = cos[:, :, : x.shape[2], :].to(x.dtype)
    s = sin[:, :, : x.shape[2], :].to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class CausalAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0
        self.arch = cfg.arch
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads if cfg.arch == "modern" else cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.qk_norm = cfg.qk_norm and (cfg.arch == "modern") and (not cfg.disable_norm)
        self.disable_rope = cfg.disable_rope

        bias = cfg.arch == "gpt2"
        self.w_q = nn.Linear(cfg.d_model, self.n_heads * self.head_dim, bias=bias)
        self.w_k = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=bias)
        self.w_v = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=bias)
        self.w_o = nn.Linear(cfg.d_model, cfg.d_model, bias=bias)
        self.w_o._residual_proj = True

        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

    def _project_qkv(
        self, x: torch.Tensor, cos: Optional[torch.Tensor], sin: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        q = self.w_q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.arch == "modern" and (not self.disable_rope) and cos is not None and sin is not None:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        return q, k, v

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor],
        sin: Optional[torch.Tensor],
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self._project_qkv(x, cos, sin)
        if self.head_dim > 256:
            # Flash/CUTLASS SDPA kernels cap head_dim at 256; use MATH backend for single-head (d=384)
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                if attn_mask is not None:
                    y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
                else:
                    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif attn_mask is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.w_o(y)

    @torch.no_grad()
    def diagnostic_forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor],
        sin: Optional[torch.Tensor],
        return_probs: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float], Optional[torch.Tensor]]:
        B, T, C = x.shape
        q, k, v = self._project_qkv(x, cos, sin)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        valid_scores = scores.masked_fill(causal_mask, 0.0)
        max_logit = float(scores.masked_fill(causal_mask, float("-inf")).amax().item())
        abs_max_logit = float(valid_scores.abs().amax().item())

        probs = F.softmax(scores.masked_fill(causal_mask, float("-inf")), dim=-1)
        entropy = -(probs * (probs.clamp_min(1e-12)).log()).sum(dim=-1)
        # Skip position 0 where entropy is trivially 0
        mean_entropy = float(entropy[..., 1:].mean().item()) if T > 1 else 0.0

        y = torch.matmul(probs.to(v.dtype), v).transpose(1, 2).contiguous().view(B, T, C)
        out = self.w_o(y)
        stats = {
            "max_logit": max_logit,
            "abs_max_logit": abs_max_logit,
            "mean_entropy": mean_entropy,
        }
        return out, stats, (probs.cpu() if return_probs else None)


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.w_down._residual_proj = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class ReLUMLP(nn.Module):
    """Parameter-matched 2-matrix ReLU FFN (d_ff_relu ≈ 1.5 * d_ff_swiglu)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d_ff_relu = int(round((1.5 * cfg.d_ff) / 64.0)) * 64
        self.w_up = nn.Linear(cfg.d_model, d_ff_relu, bias=False)
        self.w_down = nn.Linear(d_ff_relu, cfg.d_model, bias=False)
        self.w_down._residual_proj = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.relu(self.w_up(x)))


class GPT2MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.d_model, cfg.d_ff, bias=True)
        self.c_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=True)
        self.c_proj._residual_proj = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.disable_residual = cfg.disable_residual
        self.norm_placement = cfg.norm_placement
        self.disable_attn = cfg.disable_attn
        self.disable_mlp = cfg.disable_mlp

        if cfg.disable_norm:
            self.norm1 = nn.Identity()
            self.norm2 = nn.Identity()
        elif cfg.arch == "modern":
            self.norm1 = RMSNorm(cfg.d_model)
            self.norm2 = RMSNorm(cfg.d_model)
        else:
            self.norm1 = nn.LayerNorm(cfg.d_model)
            self.norm2 = nn.LayerNorm(cfg.d_model)

        self.attn = None if cfg.disable_attn else CausalAttention(cfg)
        if cfg.disable_mlp:
            self.mlp = None
        elif cfg.arch == "gpt2":
            self.mlp = GPT2MLP(cfg)
        elif cfg.mlp_act == "relu":
            self.mlp = ReLUMLP(cfg)
        else:
            self.mlp = SwiGLUMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor],
        sin: Optional[torch.Tensor],
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.attn is not None:
            if self.norm_placement == "post":
                h = self.attn(x, cos, sin, attn_mask=attn_mask)
                x = self.norm1(h if self.disable_residual else (x + h))
            else:
                h = self.attn(self.norm1(x), cos, sin, attn_mask=attn_mask)
                x = h if self.disable_residual else (x + h)

        if self.mlp is not None:
            if self.norm_placement == "post":
                h = self.mlp(x)
                x = self.norm2(h if self.disable_residual else (x + h))
            else:
                h = self.mlp(self.norm2(x))
                x = h if self.disable_residual else (x + h)
        return x


class LanguageModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.arch == "gpt2":
            self.pos_emb = nn.Embedding(cfg.context_length, cfg.d_model)
        else:
            self.pos_emb = None
            cos, sin = precompute_rope_cache(cfg.context_length, cfg.d_model // cfg.n_heads, cfg.rope_theta)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        if cfg.disable_norm:
            self.final_norm = nn.Identity()
        else:
            self.final_norm = RMSNorm(cfg.d_model) if cfg.arch == "modern" else nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self):
        std = 0.02
        resid_std = std / math.sqrt(2.0 * self.cfg.n_layers)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                s = resid_std if getattr(module, "_residual_proj", False) else std
                nn.init.normal_(module.weight, mean=0.0, std=s)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)

    def param_counts(self) -> Dict[str, int]:
        seen = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        emb = self.tok_emb.weight.numel()
        if self.pos_emb is not None:
            emb += self.pos_emb.weight.numel()
        return {
            "total": total,
            "non_emb": total - emb,
            "emb": emb,
        }

    def flops_per_token(self, seq_len: Optional[int] = None) -> Dict[str, float]:
        T = seq_len or self.cfg.context_length
        counts = self.param_counts()
        # With tied weights, tok_emb lookup is 0 FLOPs and lm_head matmul is 6*d*V FLOPs,
        # so total linear-layer FLOPs/token = 6 * (non_emb + d*V) = 6 * total (for modern).
        linear_params = counts["non_emb"] + self.cfg.d_model * self.cfg.vocab_size
        flops_6nd = 6.0 * linear_params
        # Attention QK^T + Softmax@V FLOPs/token = 12 * L * d_model * T (approx 6*L*d*T for causal half,
        # Chinchilla convention uses 12*L*d*T full or 6*L*d*T causal; record causal exact 6*L*d*T)
        attn_flops = 6.0 * self.cfg.n_layers * self.cfg.d_model * T
        return {
            "linear_6nd_per_tok": flops_6nd,
            "attn_causal_per_tok": attn_flops,
            "total_per_tok": flops_6nd + attn_flops,
        }

    def _build_doc_causal_mask(self, idx: torch.Tensor) -> torch.Tensor:
        """Build Llama-3 style block-diagonal causal mask isolating documents separated by <|endoftext|>."""
        B, T = idx.shape
        is_eos = (idx == self.cfg.eos_token_id).to(torch.int32)
        # Shift right by 1 so the <|endoftext|> token itself belongs to the ending document,
        # and the NEXT token starts a new document ID.
        doc_id = torch.zeros_like(is_eos)
        if T > 1:
            doc_id[:, 1:] = torch.cumsum(is_eos[:, :-1], dim=1)
        same_doc = doc_id[:, :, None] == doc_id[:, None, :]  # (B, T, T)
        causal = torch.tril(torch.ones((T, T), device=idx.device, dtype=torch.bool))
        return (same_doc & causal.unsqueeze(0)).unsqueeze(1)  # (B, 1, T, T) bool mask for SDPA

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = idx.shape
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            pos = torch.arange(0, T, device=idx.device, dtype=torch.long)
            x = x + self.pos_emb(pos)
            cos = sin = None
        else:
            cos, sin = self.rope_cos, self.rope_sin

        attn_mask = self._build_doc_causal_mask(idx) if self.cfg.doc_mask else None
        for blk in self.blocks:
            x = blk(x, cos, sin, attn_mask=attn_mask)
        x = self.final_norm(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
            return logits, loss
        else:
            logits = self.lm_head(x)
            return logits, None

    @torch.no_grad()
    def inspect_attention(
        self, idx: torch.Tensor, return_probs: bool = False
    ) -> Tuple[List[Dict[str, float]], Optional[List[torch.Tensor]]]:
        """Collect per-layer max attention logit & entropy (and optionally full attention maps)."""
        B, T = idx.shape
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            pos = torch.arange(0, T, device=idx.device, dtype=torch.long)
            x = x + self.pos_emb(pos)
            cos = sin = None
        else:
            cos, sin = self.rope_cos, self.rope_sin

        layer_stats: List[Dict[str, float]] = []
        attn_maps: Optional[List[torch.Tensor]] = [] if return_probs else None
        for i, blk in enumerate(self.blocks):
            if blk.attn is not None:
                attn_in = x if blk.norm_placement == "post" else blk.norm1(x)
                attn_out, st, probs = blk.attn.diagnostic_forward(attn_in, cos, sin, return_probs=return_probs)
                st["layer"] = i
                layer_stats.append(st)
                if return_probs and probs is not None:
                    attn_maps.append(probs)
                if blk.norm_placement == "post":
                    x = blk.norm1(attn_out if blk.disable_residual else (x + attn_out))
                else:
                    x = attn_out if blk.disable_residual else (x + attn_out)
            if blk.mlp is not None:
                if blk.norm_placement == "post":
                    h = blk.mlp(x)
                    x = blk.norm2(h if blk.disable_residual else (x + h))
                else:
                    h = blk.mlp(blk.norm2(x))
                    x = h if blk.disable_residual else (x + h)
        return layer_stats, attn_maps

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        eos_token_id: Optional[int] = 50256,
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.context_length :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :].float()
            # Mask padded vocab slots >= 50257
            if logits.shape[-1] > 50257:
                logits[:, 50257:] = float("-inf")
            if temperature <= 0.0:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                    probs = F.softmax(sorted_logits, dim=-1)
                    cum_probs = torch.cumsum(probs, dim=-1)
                    mask = cum_probs - probs > top_p
                    sorted_logits[mask] = float("-inf")
                    logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
                probs = F.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_tok], dim=1)
            if eos_token_id is not None and (next_tok == eos_token_id).all():
                break
        return idx
