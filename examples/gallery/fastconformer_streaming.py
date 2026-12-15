"""NeMo's cache-aware streaming FastConformer, written out from NeMo's code.

DERIVED FROM NVIDIA NEMO, WHICH IS APACHE-2.0-LICENSED; the notice is in this
repository's `THIRD_PARTY_NOTICES.md`. The modules follow
`nemo/collections/asr/modules/conformer_encoder.py`, `rnnt.py` and `conv_asr.py`, and
`parts/submodules/subsampling.py`, `conformer_modules.py`,
`multi_head_attention.py` and `causal_convs.py`, at commit 2972184 of
<https://github.com/NVIDIA/NeMo>. The sizes are those in the `model_config.yaml`
of the released `nvidia/stt_en_fastconformer_hybrid_large_streaming_multi`
(cache-aware FastConformer-Hybrid, about 114 M parameters). Papers: Rekesh et al.,
"Fast Conformer with linearly scalable attention", arXiv:2305.05084; Noroozi et
al., "Stateful Conformer with cache-based inference for streaming ASR",
arXiv:2312.17279.

WHAT IT DOES. A hybrid: one encoder feeding two heads. The transducer head writes
the words: an LSTM summarizes everything written so far, and a joint network
scores every word piece (or "nothing yet") for each pairing of an encoder frame
and a history. The CTC head reads word pieces straight off the encoder; it is
trained alongside and can decode on its own.

THE ENCODER. Three causal convolutions, each halving time and frequency, take
filterbank frames from one every 10 ms to one every 80 ms; then 17 Conformer
layers, 512 wide: half a feed-forward step, self-attention with relative
positions, a causal convolution, the other half feed-forward, and a layer norm.

THE STREAMING DRAWN HERE. The model's default and largest lookahead: chunks of 14
frames (1.12 s), each attending to itself and the 5 chunks (70 frames) before it.
It was trained with lookaheads of 13, 6, 1 and 0 frames; only the mask changes.
The convolutions look only backward. This is the full-utterance forward pass with
that mask; deployed, it runs chunk by chunk with caches, to the same result.

WHAT IS LEFT OUT. Dropout, spec augmentation, the padding masks (one utterance
here, so they mask nothing), the mel-spectrogram front end (a fixed window and
filterbank, 20,960 numbers, nothing trained), caching, decoding and the weights.

CHECKED. 114,752,514 parameters: the released checkpoint's tensors, read from its
`model_weights.ckpt`, less the front end's fixed window and filterbank.
`tests/test_fastconformer.py` checks it.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURES = 80
D_MODEL = 512
LAYERS = 17
HEADS = 8
FF = 4 * D_MODEL
CONV_KERNEL = 9
SUB_CHANNELS = 256
VOCAB = 1024                    # + 1 blank
PRED_HIDDEN = JOINT_HIDDEN = 640
LEFT_CONTEXT, LOOKAHEAD = 70, 13
INF_VAL = 10000.0


class CausalConv2D(nn.Conv2d):
    """Pad kernel-1 before and stride-1 after, in time and frequency alike."""

    def __init__(self, n_in, n_out, kernel_size, stride, groups=1):
        super().__init__(n_in, n_out, kernel_size, stride, padding=0, groups=groups)
        self.left, self.right = kernel_size - 1, stride - 1

    def forward(self, x):
        x = F.pad(x, (self.left, self.right, self.left, self.right))
        return super().forward(x)


class ConvSubsampling(nn.Module):
    """`dw_striding`, causal: time and frequency each divided by 8."""

    def __init__(self):
        super().__init__()
        c = SUB_CHANNELS
        self.conv = nn.Sequential(
            CausalConv2D(1, c, 3, 2), nn.ReLU(),
            CausalConv2D(c, c, 3, 2, groups=c), nn.Conv2d(c, c, 1), nn.ReLU(),
            CausalConv2D(c, c, 3, 2, groups=c), nn.Conv2d(c, c, 1), nn.ReLU())
        freq = FEATURES
        for _ in range(3):
            freq = (freq + 3 - 3) // 2 + 1
        self.out = nn.Linear(c * freq, D_MODEL)

    def forward(self, x):
        x = self.conv(x.unsqueeze(1))                 # (batch, channels, time, freq)
        b, c, t, f = x.shape
        return self.out(x.transpose(1, 2).reshape(b, t, -1))


def rel_positions(length, d_model):
    """`RelPositionalEncoding`: sines and cosines for offsets length-1 .. -(length-1)."""
    positions = torch.arange(length - 1, -length, -1, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                         * -(math.log(INF_VAL) / d_model))
    pe = torch.zeros(positions.shape[0], d_model)
    pe[:, 0::2] = torch.sin(positions * div_term)
    pe[:, 1::2] = torch.cos(positions * div_term)
    return pe.unsqueeze(0)


class ConformerFeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(D_MODEL, FF)
        self.linear2 = nn.Linear(FF, D_MODEL)

    def forward(self, x):
        return self.linear2(F.silu(self.linear1(x)))


class RelPositionMultiHeadAttention(nn.Module):
    """Transformer-XL attention: content and position terms, each with its own bias."""

    def __init__(self):
        super().__init__()
        self.h, self.d_k = HEADS, D_MODEL // HEADS
        self.linear_q = nn.Linear(D_MODEL, D_MODEL)
        self.linear_k = nn.Linear(D_MODEL, D_MODEL)
        self.linear_v = nn.Linear(D_MODEL, D_MODEL)
        self.linear_out = nn.Linear(D_MODEL, D_MODEL)
        self.linear_pos = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(self.h, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.zeros(self.h, self.d_k))

    @staticmethod
    def rel_shift(x):
        b, h, qlen, pos_len = x.shape
        x = F.pad(x, (1, 0)).view(b, h, -1, qlen)
        return x[:, :, 1:].reshape(b, h, qlen, pos_len)

    def forward(self, x, mask, pos_emb):
        b, t, _ = x.shape
        q = self.linear_q(x).view(b, t, self.h, self.d_k)
        k = self.linear_k(x).view(b, t, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(x).view(b, t, self.h, self.d_k).transpose(1, 2)
        p = self.linear_pos(pos_emb).view(1, -1, self.h, self.d_k).transpose(1, 2)
        content = torch.matmul((q + self.pos_bias_u).transpose(1, 2), k.transpose(-2, -1))
        position = self.rel_shift(
            torch.matmul((q + self.pos_bias_v).transpose(1, 2), p.transpose(-2, -1)))
        scores = (content + position[:, :, :, :t]) / math.sqrt(self.d_k)
        mask = mask.unsqueeze(1)
        attn = torch.softmax(scores.masked_fill(mask, -INF_VAL), dim=-1)
        attn = attn.masked_fill(mask, 0.0)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, D_MODEL)
        return self.linear_out(out)


class ConformerConvolution(nn.Module):
    """Pointwise + GLU, a causal depthwise filter, layer norm, Swish, pointwise."""

    def __init__(self):
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(D_MODEL, 2 * D_MODEL, 1)
        self.depthwise_conv = nn.Conv1d(D_MODEL, D_MODEL, CONV_KERNEL, groups=D_MODEL)
        self.batch_norm = nn.LayerNorm(D_MODEL)     # NeMo's name; a layer norm here
        self.pointwise_conv2 = nn.Conv1d(D_MODEL, D_MODEL, 1)

    def forward(self, x):
        x = F.linear(x, self.pointwise_conv1.weight.squeeze(-1), self.pointwise_conv1.bias)
        x = F.glu(x, dim=-1).transpose(1, 2)
        x = self.depthwise_conv(F.pad(x, (CONV_KERNEL - 1, 0)))
        x = F.silu(self.batch_norm(x.transpose(1, 2)))
        return F.linear(x, self.pointwise_conv2.weight.squeeze(-1), self.pointwise_conv2.bias)


class ConformerLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_feed_forward1 = nn.LayerNorm(D_MODEL)
        self.feed_forward1 = ConformerFeedForward()
        self.norm_conv = nn.LayerNorm(D_MODEL)
        self.conv = ConformerConvolution()
        self.norm_self_att = nn.LayerNorm(D_MODEL)
        self.self_attn = RelPositionMultiHeadAttention()
        self.norm_feed_forward2 = nn.LayerNorm(D_MODEL)
        self.feed_forward2 = ConformerFeedForward()
        self.norm_out = nn.LayerNorm(D_MODEL)

    def forward(self, x, att_mask, pos_emb):
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), att_mask, pos_emb)
        x = x + self.conv(self.norm_conv(x))
        x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        return self.norm_out(x)


class ConformerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre_encode = ConvSubsampling()
        self.register_buffer("pe", rel_positions(5000, D_MODEL), persistent=False)
        self.layers = nn.ModuleList([ConformerLayer() for _ in range(LAYERS)])

    def att_mask(self, t):
        """True where a frame may NOT look: `chunked_limited`, [70, 13]."""
        chunk = LOOKAHEAD + 1
        idx = torch.div(torch.arange(t), chunk, rounding_mode="trunc")
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        visible = (diff <= LEFT_CONTEXT // chunk) & (diff >= 0)
        return ~visible.unsqueeze(0)

    def forward(self, features):                   # (batch, 80, frames)
        x = self.pre_encode(features.transpose(1, 2))
        t = x.shape[1]
        x = x * math.sqrt(D_MODEL)                     # xscaling
        center = self.pe.shape[1] // 2 + 1
        pos_emb = self.pe[:, center - t:center + t - 1]
        mask = self.att_mask(t)
        for layer in self.layers:
            x = layer(x, mask, pos_emb)
        return x                                       # (batch, frames, 512)


class RNNTDecoder(nn.Module):
    """The prediction network: an embedding and one LSTM over what was written."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB + 1, PRED_HIDDEN, padding_idx=VOCAB)
        self.lstm = nn.LSTM(PRED_HIDDEN, PRED_HIDDEN, batch_first=True)

    def forward(self, tokens):
        y = self.embed(tokens)
        start = torch.zeros(y.shape[0], 1, y.shape[2])
        g, _ = self.lstm(torch.cat([start, y], dim=1))   # the start, then each piece
        return g


class RNNTJoint(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Linear(D_MODEL, JOINT_HIDDEN)
        self.pred = nn.Linear(PRED_HIDDEN, JOINT_HIDDEN)
        self.out = nn.Linear(JOINT_HIDDEN, VOCAB + 1)    # NeMo: joint_net.2

    def forward(self, f, g):
        x = self.enc(f).unsqueeze(2) + self.pred(g).unsqueeze(1)
        return self.out(F.relu(x)).log_softmax(dim=-1)  # NeMo applies it off the GPU


class ConvASRDecoder(nn.Module):
    """The CTC head: one 1x1 convolution to the word pieces and a blank."""

    def __init__(self):
        super().__init__()
        self.decoder_layers = nn.Conv1d(D_MODEL, VOCAB + 1, 1)

    def forward(self, encoded):
        return self.decoder_layers(encoded.transpose(1, 2)).transpose(1, 2).log_softmax(-1)


class HybridRNNTCTC(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ConformerEncoder()
        self.decoder = RNNTDecoder()
        self.joint = RNNTJoint()
        self.ctc_decoder = ConvASRDecoder()

    def forward(self, features, tokens):
        encoded = self.encoder(features)
        return self.joint(encoded, self.decoder(tokens)), self.ctc_decoder(encoded)


def build_fastconformer():
    return HybridRNNTCTC()


def parameters():
    with torch.device("meta"):
        return sum(p.numel() for p in HybridRNNTCTC().parameters())


if __name__ == "__main__":
    print(f"{parameters():,}")
