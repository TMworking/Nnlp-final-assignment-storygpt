"""Decoder-only Transformer (StoryGPT) implemented from scratch.

Pre-LN blocks, causal multi-head attention written as explicit matrix
operations (no ``nn.MultiheadAttention`` / ``nn.Transformer``), learned
position embeddings, optional weight tying between token embeddings and the
output projection.

All generation / training helpers live in separate modules to keep this file
focused on the model definition. Interface follows the lab spec:

    logits = model(input_ids, attention_mask=None)   # [B,T] -> [B,T,V]
"""

from __future__ import annotations

import torch
import torch.nn as nn


def causal_attention(q, k, v, allowed):
    """Manual causal multi-head attention (adapters target this function).

    ``q, k, v``: [B,H,T,d]; ``allowed``: bool tensor broadcastable to
    [B,H,T,T] or [T,T] where ``True`` permits the (query, key) connection.
    Returns [B,H,T,d].
    """
    d = q.size(-1)
    scores = (q @ k.transpose(-1, -2)) / (d**0.5)
    if allowed is not None:
        scores = scores.masked_fill(~allowed, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ v


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must divide by n_heads={n_heads}")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, attention_mask=None, seq_len: int | None = None):
        # x: [B,T,D]
        B, T, D = x.shape
        qkv = self.qkv(x)  # [B,T,3D]
        q, k, v = qkv.chunk(3, dim=-1)
        h = self.d_head

        def split_heads(t):
            return t.view(B, T, self.n_heads, h).transpose(1, 2)  # [B,H,T,h]

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        # Causal mask (upper-triangular forbidden) + key padding mask.
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        if attention_mask is not None:
            # attention_mask: [B,T] True for real tokens (keys).
            pad = attention_mask.unsqueeze(1).unsqueeze(1)  # [B,1,1,T]
            allowed = causal.unsqueeze(0).unsqueeze(0) & pad
        else:
            allowed = causal.unsqueeze(0).unsqueeze(0)

        # A row with no allowed keys would produce NaN after softmax, but with
        # right padding every real query sees at least itself; padding rows
        # with zero keys are not used downstream.
        out = causal_attention(q, k, v, allowed)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(self.attn_drop(out))


class TransformerBlock(nn.Module):
    """Pre-LN block: x + Attn(LN(x));  x + FFN(LN(x))."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, attention_mask=None):
        x = x + self.drop(self.attn(self.ln1(x), attention_mask=attention_mask))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


class StoryGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ff: int = 1024,
        context_length: int = 256,
        dropout: float = 0.0,
        tie_embeddings: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(context_length, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.ln_final = nn.LayerNorm(d_model)
        self.tie_embeddings = tie_embeddings
        if tie_embeddings:
            self.head = None  # weight tied to token_embedding
        else:
            self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids, attention_mask=None):
        B, T = input_ids.shape
        if T > self.context_length:
            raise ValueError(
                f"Sequence length {T} exceeds context_length {self.context_length}. "
                "Slide the window before calling the model."
            )
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)  # [1,T]
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x, attention_mask=attention_mask)
        x = self.ln_final(x)
        if self.tie_embeddings:
            return x @ self.token_embedding.weight.t()  # [B,T,V]
        return self.head(x)

    def num_parameters(self) -> int:
        seen = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total
