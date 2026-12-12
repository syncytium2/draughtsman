"""Whisper in five published sizes, from one definition.

DERIVED FROM OPENAI'S WHISPER, WHICH IS MIT-LICENSED. Copyright (c) 2022 OpenAI;
the notice is in this repository's `THIRD_PARTY_NOTICES.md`. The attention block
and the sinusoidal positions are the ones in `whisper_tiny.py`, repeated so that
this file stands alone. That file's docstring says what is faithful and what is
left out, and all of it holds here too.

THE SIZES DIFFER ONLY IN NUMBERS. `SIZES` holds them, read from the `config.json`
of each released model (`openai/whisper-<size>`). Turbo is the odd one out: a large
encoder with a four-layer decoder, 128 frequency bands instead of 80, and one more
word piece.

Run this file to print the parameter counts. It builds each model without
allocating its weights, so large-v3-turbo needs no more memory than tiny:

    python examples/gallery/whisper_sizes.py

These counts leave out the audio positions, which are computed and never trained.
OpenAI's README lists slightly larger round numbers: 39, 74, 244, 769 and 809 M.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_AUDIO_CTX = 1500
N_TEXT_CTX = 448

#: size: (bands, width, heads, encoder layers, decoder layers, word pieces)
SIZES = {
    "tiny": (80, 384, 6, 4, 4, 51865),
    "base": (80, 512, 8, 6, 6, 51865),
    "small": (80, 768, 12, 12, 12, 51865),
    "medium": (80, 1024, 16, 24, 24, 51865),
    "large-v3-turbo": (128, 1280, 20, 32, 4, 51866),
}


def sinusoids(length: int, channels: int, max_timescale: int = 10000):
    """Whisper's audio positions: computed, never trained."""
    log_timescale_increment = math.log(max_timescale) / (channels // 2 - 1)
    inv_timescales = torch.exp(
        -log_timescale_increment * torch.arange(channels // 2))
    scaled = torch.arange(length)[:, None] * inv_timescales[None, :]
    return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=1)


class MultiHeadAttention(nn.Module):
    """Written out, as Whisper writes it: no bias on the key projection."""

    def __init__(self, n_state: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.query = nn.Linear(n_state, n_state)
        self.key = nn.Linear(n_state, n_state, bias=False)
        self.value = nn.Linear(n_state, n_state)
        self.out = nn.Linear(n_state, n_state)

    def forward(self, x, xa=None, mask=None):
        q = self.query(x)
        source = x if xa is None else xa
        k = self.key(source)
        v = self.value(source)

        b, t, d = q.shape
        h = self.n_head
        q = q.view(b, t, h, d // h).permute(0, 2, 1, 3)
        k = k.view(b, k.shape[1], h, d // h).permute(0, 2, 1, 3)
        v = v.view(b, v.shape[1], h, d // h).permute(0, 2, 1, 3)

        w = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        w = w.permute(0, 2, 1, 3).reshape(b, t, d)
        return self.out(w)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, n_state: int, n_head: int, cross_attention: bool = False):
        super().__init__()
        self.attn = MultiHeadAttention(n_state, n_head)
        self.attn_ln = nn.LayerNorm(n_state)
        self.cross_attn = (MultiHeadAttention(n_state, n_head)
                           if cross_attention else None)
        self.cross_attn_ln = nn.LayerNorm(n_state) if cross_attention else None
        self.mlp = nn.Sequential(
            nn.Linear(n_state, n_state * 4), nn.GELU(),
            nn.Linear(n_state * 4, n_state))
        self.mlp_ln = nn.LayerNorm(n_state)

    def forward(self, x, xa=None, mask=None):
        x = x + self.attn(self.attn_ln(x), mask=mask)
        if self.cross_attn is not None:
            x = x + self.cross_attn(self.cross_attn_ln(x), xa=xa)
        return x + self.mlp(self.mlp_ln(x))


class AudioEncoder(nn.Module):
    def __init__(self, bands, width, heads, layers):
        super().__init__()
        self.conv1 = nn.Conv1d(bands, width, 3, padding=1)
        self.conv2 = nn.Conv1d(width, width, 3, stride=2, padding=1)
        self.register_buffer("positional_embedding", sinusoids(N_AUDIO_CTX, width))
        self.blocks = nn.ModuleList(
            [ResidualAttentionBlock(width, heads) for _ in range(layers)])
        self.ln_post = nn.LayerNorm(width)

    def forward(self, mel):
        x = F.gelu(self.conv1(mel))
        x = F.gelu(self.conv2(x))
        x = x.permute(0, 2, 1) + self.positional_embedding
        for block in self.blocks:
            x = block(x)
        return self.ln_post(x)


class TextDecoder(nn.Module):
    def __init__(self, width, heads, layers, vocab):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab, width)
        self.positional_embedding = nn.Parameter(torch.zeros(N_TEXT_CTX, width))
        self.blocks = nn.ModuleList(
            [ResidualAttentionBlock(width, heads, cross_attention=True)
             for _ in range(layers)])
        self.ln = nn.LayerNorm(width)
        mask = torch.full((N_TEXT_CTX, N_TEXT_CTX), float("-inf")).triu_(1)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, tokens, audio):
        n = tokens.shape[1]
        x = self.token_embedding(tokens) + self.positional_embedding[:n]
        mask = self.mask[:n, :n]
        for block in self.blocks:
            x = block(x, xa=audio, mask=mask)
        # Tied weights: the output projection IS the token embedding.
        return self.ln(x) @ self.token_embedding.weight.transpose(0, 1)


class Whisper(nn.Module):
    def __init__(self, size):
        super().__init__()
        bands, width, heads, encoder, decoder, vocab = SIZES[size]
        self.encoder = AudioEncoder(bands, width, heads, encoder)
        self.decoder = TextDecoder(width, heads, decoder, vocab)

    def forward(self, mel, tokens):
        return self.decoder(tokens, self.encoder(mel))


def build_whisper_small():
    return Whisper("small")


def parameters(size):
    with torch.device("meta"):
        return sum(p.numel() for p in Whisper(size).parameters())


if __name__ == "__main__":
    for size in SIZES:
        print(f"{size:16}{parameters(size):>13,}")
