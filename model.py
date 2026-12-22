"""2-layer decoder-only transformer for modular addition.

Hook points (see hooks.py): for each block i —
  blocks.i.attn  (attention sublayer output, pre-residual)
  blocks.i.mlp   (mlp sublayer output, pre-residual)
  blocks.i       (residual stream after block i)
The unembedding reads the final residual stream.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.heads = heads
        self.dh = d // heads

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.heads, self.dh).transpose(1, 2)
        k = k.view(B, T, self.heads, self.dh).transpose(1, 2)
        v = v.view(B, T, self.heads, self.dh).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, d))


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 4 * d), 
                                 nn.GELU(), 
                                 nn.Linear(4 * d, d))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = Attention(d, heads)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = MLP(d)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyAdd(nn.Module):
    """[a, +, b, =] -> c, c = (a+b) % P. Logits at position 3 ('=')
    predict c; the answer token at position 4 is never attended to."""

    def __init__(self, P=113, d=128, heads=4, layers=2, max_len=8):
        super().__init__()
        self.P = P
        self.emb = nn.Embedding(P + 2, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, P + 2, bias=False)
        self.d = d

    def forward(self, ids):
        B, T = ids.shape
        x = self.emb(ids) + self.pos.weight[:T]
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))
