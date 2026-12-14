"""Target-speaker Whisper (DiCoW), written out from its reference code.

DERIVED FROM BUT SPEECH@FIT'S TS-ASR-WHISPER (Apache-2.0) AND OPENAI'S WHISPER
(MIT); both notices are in this repository's `THIRD_PARTY_NOTICES.md`. The Whisper
blocks are the ones in `whisper_sizes.py`, repeated so that this file stands alone.
The additions follow `src/models/dicow/encoder.py`, `FDDT.py` and `layers.py` at
commit 4f100c0 of <https://github.com/BUTSpeechFIT/TS-ASR-Whisper>.

PAPERS. Polok et al., "Target speaker ASR with Whisper", arXiv:2409.09543, which
introduces the conditioning; and Polok et al., "DiCoW: Diarization-Conditioned
Whisper for target speaker automatic speech recognition", arXiv:2501.00114, whose
model was released as `BUT-FIT/DiCoW_v1`.

WHAT IT DOES. Whisper is told whose words to write down by a diarization, not by a
voiceprint. For every encoder frame the diarization gives four probabilities: that
nobody speaks (silence), that only the target speaks, that only others speak, or
that the target and others overlap. Before each encoder layer, a small layer
(FDDT, frame-level diarization-dependent transformation) scales and shifts every
frame four ways, once per class, and mixes the four results in those proportions.
The rest is Whisper large-v3-turbo, unchanged, plus a second output used in
training: a CTC head on the encoder.

THE SIZES, from the released `config.json` of `BUT-FIT/DiCoW_v1`: Whisper
large-v3-turbo (128 bands, width 1280, 20 heads, 32 encoder layers, 4 decoder
layers, 51,866 word pieces); an FDDT before every encoder layer, diagonal, with a
scale and a shift per class; the CTC head is one self-attention, two convolutions
that each halve the frame rate, and a projection to the word pieces plus one blank.

CHECKED. The parameter count below plus Whisper's 1,920,000 audio positions, which
the released checkpoint stores and this file computes, gives 891,983,360: the size
Hugging Face reports for `BUT-FIT/DiCoW_v1`. `tests/test_dicow.py` checks it.

WHAT IS LEFT OUT. Training, decoding, the tokenizer and the weights. The released
v3 models add one more FDDT before the audio positions (10,240 parameters); this
file draws v1, the model of the DiCoW paper. The diarization itself comes from a
separate system (the papers use DiariZen) and is an input here, four rows of
probabilities at the encoder's 50 frames a second.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_AUDIO_CTX = 1500
N_TEXT_CTX = 448
BANDS, WIDTH, HEADS, ENCODER_LAYERS, DECODER_LAYERS, VOCAB = (
    128, 1280, 20, 32, 4, 51866)
#: The diarization's classes, in the order of the mask's rows.
CLASSES = ("silence", "target", "non_target", "overlap")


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


class DiagonalLinear(nn.Module):
    """A scale and a shift per channel: the reference's `CustomDiagonalLinear`."""

    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        return x * self.weight + self.bias


class FDDT(nn.Module):
    """Four versions of every frame, mixed by the diarization's probabilities."""

    def __init__(self, width):
        super().__init__()
        self.silence = DiagonalLinear(width)
        self.target = DiagonalLinear(width)
        self.non_target = DiagonalLinear(width)
        self.overlap = DiagonalLinear(width)

    def forward(self, x, stno):
        # stno: (batch, 4, frames), one row per class in CLASSES' order.
        p = stno.unsqueeze(-1)
        return (self.silence(x) * p[:, 0] + self.target(x) * p[:, 1]
                + self.non_target(x) * p[:, 2] + self.overlap(x) * p[:, 3])


class AudioEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(BANDS, WIDTH, 3, padding=1)
        self.conv2 = nn.Conv1d(WIDTH, WIDTH, 3, stride=2, padding=1)
        self.register_buffer("positional_embedding", sinusoids(N_AUDIO_CTX, WIDTH))
        self.fddts = nn.ModuleList([FDDT(WIDTH) for _ in range(ENCODER_LAYERS)])
        self.blocks = nn.ModuleList(
            [ResidualAttentionBlock(WIDTH, HEADS) for _ in range(ENCODER_LAYERS)])
        self.ln_post = nn.LayerNorm(WIDTH)

    def forward(self, mel, stno):
        x = F.gelu(self.conv1(mel))
        x = F.gelu(self.conv2(x))
        x = x.permute(0, 2, 1) + self.positional_embedding
        for fddt, block in zip(self.fddts, self.blocks):
            x = block(fddt(x, stno))
        return self.ln_post(x)


class CTCHead(nn.Module):
    """The encoder's own transcript, used in training: no residual, no norm."""

    def __init__(self):
        super().__init__()
        self.attn = MultiHeadAttention(WIDTH, HEADS)
        self.subsample_conv1 = nn.Conv1d(WIDTH, WIDTH, 3, stride=2, padding=1,
                                         bias=False)
        self.subsample_conv2 = nn.Conv1d(WIDTH, WIDTH, 3, stride=2, padding=1,
                                         bias=False)
        self.lm_head = nn.Linear(WIDTH, VOCAB + 1, bias=False)  # + the blank

    def forward(self, audio):
        x = self.attn(audio).transpose(1, 2)
        x = self.subsample_conv2(self.subsample_conv1(x)).transpose(1, 2)
        return self.lm_head(x)


class TextDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(VOCAB, WIDTH)
        self.positional_embedding = nn.Parameter(torch.zeros(N_TEXT_CTX, WIDTH))
        self.blocks = nn.ModuleList(
            [ResidualAttentionBlock(WIDTH, HEADS, cross_attention=True)
             for _ in range(DECODER_LAYERS)])
        self.ln = nn.LayerNorm(WIDTH)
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


class DiCoW(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AudioEncoder()
        self.ctc = CTCHead()
        self.decoder = TextDecoder()

    def forward(self, mel, tokens, stno):
        audio = self.encoder(mel, stno)
        return self.decoder(tokens, audio), self.ctc(audio)


def build_dicow():
    return DiCoW()


def parameters():
    with torch.device("meta"):
        return sum(p.numel() for p in DiCoW().parameters())


if __name__ == "__main__":
    print(f"{parameters():,} trained, "
          f"{parameters() + N_AUDIO_CTX * WIDTH:,} with the audio positions")
