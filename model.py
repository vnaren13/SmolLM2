import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass

@dataclass
class SmolLM2Config:
    dim: int = 576
    n_layers: int = 30
    n_heads: int = 9
    n_kv_heads: int = 3
    vocab_size: int = 49152
    multiple_of: int = 48
    norm_eps: float = 1e-5
    max_seq_len: int = 8192
    dropout: float = 0.0
    intermediate_size: int = 1536
    rope_theta: float = 100000.0

def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)  # type: ignore
    freqs = torch.outer(t, freqs).float()  # type: ignore
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis

def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
    ndim = x.ndim
    assert 0 <= 1 < ndim
    assert freqs_cis.shape == (x.shape[1], x.shape[-1])
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(*shape)

def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor):
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = reshape_for_broadcast(freqs_cis, xq_)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_heads
        self.n_kv_head = config.n_kv_heads
        self.head_dim = config.dim // config.n_heads
        self.dim = config.dim
        
        # Flash Attention 2.0 Check
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')

        self.wq = nn.Linear(config.dim, config.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.dim, config.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(config.dim, config.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(config.n_heads * self.head_dim, config.dim, bias=False)

    def forward(self, x, freqs_cis):
        B, T, C = x.size()
        q = self.wq(x).view(B, T, self.n_head, self.head_dim)
        k = self.wk(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.wv(x).view(B, T, self.n_kv_head, self.head_dim)

        q, k = apply_rotary_emb(q, k, freqs_cis=freqs_cis)

        q = q.transpose(1, 2) # (B, nh, T, hs)
        k = k.transpose(1, 2) # (B, nkv, T, hs)
        v = v.transpose(1, 2) # (B, nkv, T, hs)

        # GQA: Repeat KV heads
        if self.n_kv_head != self.n_head:
            k = k.repeat_interleave(self.n_head // self.n_kv_head, dim=1)
            v = v.repeat_interleave(self.n_head // self.n_kv_head, dim=1)

        if self.flash:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # Manual attention fallback (omitted for brevity, use flash!)
            pass 
            
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(y)

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_dim = config.intermediate_size
        self.gate_proj = nn.Linear(config.dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(config.dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, config.dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

class SmolLM2(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "attention": CausalSelfAttention(config),
                "feed_forward": MLP(config),
                "attention_norm": RMSNorm(config.dim, eps=config.norm_eps),
                "ffn_norm": RMSNorm(config.dim, eps=config.norm_eps),
            }) for _ in range(config.n_layers)
        ])
        self.norm = RMSNorm(config.dim, eps=config.norm_eps)
        # Weight tying: output head shares weights with embeddings
        self.lm_head_weight = self.embed.weight 
        
        # Precompute RoPE frequencies
        head_dim = config.dim // config.n_heads
        self.freqs_cis = precompute_freqs_cis(head_dim, config.max_seq_len, config.rope_theta)

    def forward(self, idx, targets=None):
        B, T = idx.size()
        x = self.embed(idx)
        
        # Get RoPE frequencies for current sequence length
        freqs_cis = self.freqs_cis[:T].to(x.device)

        for layer in self.layers:
            x = x + layer["attention"](layer["attention_norm"](x), freqs_cis)
            x = x + layer["feed_forward"](layer["ffn_norm"](x))
            
        x = self.norm(x)
        
        if targets is not None:
            # Optimize: Only compute loss on last token if needed, or full sequence
            logits = F.linear(x, self.lm_head_weight)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss
        
        logits = F.linear(x[:, [-1], :], self.lm_head_weight)
        return logits, None