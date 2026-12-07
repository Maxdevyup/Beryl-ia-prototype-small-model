import torch
import torch.nn as nn


class Block(nn.Module):
    def __init__(self, embed_dim, block_size, n_heads):
        super().__init__()
        if n_heads <= 0 or embed_dim % n_heads != 0:
            raise ValueError("embed_dim must be divisible by a positive n_heads")

        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.ln1 = nn.LayerNorm(embed_dim)
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))
        self.ln2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )

    def forward(self, x):
        batch_size, sequence_length, embed_dim = x.shape
        normalized = self.ln1(x)
        q, k, v = self.qkv(normalized).chunk(3, dim=-1)

        q = q.view(batch_size, sequence_length, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, sequence_length, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, sequence_length, self.n_heads, self.head_dim).transpose(1, 2)

        attention = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attention = attention.masked_fill(self.mask[:sequence_length, :sequence_length] == 0, float("-inf"))
        attention = torch.softmax(attention, dim=-1)
        attended = (attention @ v).transpose(1, 2).contiguous().view(
            batch_size, sequence_length, embed_dim
        )
        x = x + self.proj(attended)
        return x + self.mlp(self.ln2(x))


class Prototypemodel(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, block_size=64, n_heads=4, n_layers=4):
        super().__init__()
        if n_layers <= 0:
            raise ValueError("n_layers must be positive")

        self.block_size = block_size
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(block_size, embed_dim)
        self.blocks = nn.Sequential(
            *(Block(embed_dim, block_size, n_heads) for _ in range(n_layers))
        )
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        if x.dim() not in (1, 2):
            raise ValueError("Input must have shape [T] or [B, T]")

        is_unbatched = x.dim() == 1
        if is_unbatched:
            x = x.unsqueeze(0)

        sequence_length = x.size(1)
        if sequence_length > self.block_size:
            raise ValueError(f"Input sequence length exceeds block_size ({self.block_size})")

        x = self.emb(x)
        positions = torch.arange(sequence_length, device=x.device)
        x = x + self.pos_emb(positions)
        x = self.ln_f(self.blocks(x))
        if is_unbatched:
            x = x.squeeze(0)
        return self.head(x)
