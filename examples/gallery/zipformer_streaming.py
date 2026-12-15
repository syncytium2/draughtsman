"""The streaming Zipformer transducer, written out from icefall's code.

DERIVED FROM K2-FSA'S ICEFALL, WHICH IS APACHE-2.0-LICENSED; the notice is in this
repository's `THIRD_PARTY_NOTICES.md`. The modules follow
`egs/librispeech/ASR/zipformer/` (`zipformer.py`, `scaling.py`, `subsampling.py`,
`decoder.py`, `joiner.py`) at commit cfa0f4e of <https://github.com/k2-fsa/icefall>,
with the sizes `train.py` uses by default and `--causal 1`: the "normal-scaled"
streaming model whose weights are `Zengwei/icefall-asr-librispeech-streaming-
zipformer-2023-05-17`, the kind sherpa-onnx runs on phones. Paper: Yao et al.,
"Zipformer: A faster and better encoder for automatic speech recognition",
ICLR 2024, arXiv:2310.11230.

WHAT IT DOES. A transducer: an encoder turns sound into a frame every 40 ms, a
small decoder summarizes the last two word pieces written, and a joiner scores
every word piece (or "nothing yet") for each pairing of the two. It streams because
the encoder only looks at its own chunk and the chunks before it.

THE ENCODER IS SIX STACKS AT DIFFERENT RATES. After a convolutional front end
(100 frames a second in, 50 out), the stacks run at 50, 25, 12.5, 6.25, 12.5 and
25 frames a second, with widths 192, 256, 384, 512, 384 and 256. Each slower stack
averages neighboring frames on the way in (`SimpleDownsample`), repeats them on the
way out (`SimpleUpsample`), and blends with what came in (`BypassModule`). Each
layer computes one set of attention weights and uses it three times: for a
"nonlinear attention" and for two ordinary ones.

THE STREAMING DRAWN HERE. icefall's first streaming row: chunks of 16 frames at
50 per second (320 ms), each seeing 128 frames of left context, applied as a mask
on full-utterance attention ("simulated streaming", which gives the same
results as chunk-by-chunk decoding there). The causal convolutions are
`ChunkCausalDepthwiseConv1d`: a half-width causal filter plus a full-width
filter inside each chunk.

WHAT IS LEFT OUT. `Balancer`, `Whiten`, `ScaleGrad` and the dropouts and skip
rates act only in training and are the identity in a forward pass, so they are
gone; so is chunk-by-chunk decoding with caches, decoding search, the tokenizer
(500 word pieces) and the weights. The joiner is drawn over the whole grid of
frames and word-piece histories, as in training without pruning; in decoding it is
called for one pair at a time.

CHECKED. This model has 65,592,171 parameters, every one of them used. icefall's
layer also declares a `bypass_scale` its forward pass never reads (5,760 in all;
the bypass modules have their own), and training adds two projections to the word
pieces for the pruned transducer loss (513,000). Together that makes 66,110,931,
the number icefall's results page gives for this model. `tests/test_zipformer.py`
checks the sum.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURES = 80
VOCAB = 500
CONTEXT = 2
DIM = (192, 256, 384, 512, 384, 256)
LAYERS = (2, 2, 3, 4, 3, 2)
DOWNSAMPLE = (1, 2, 4, 8, 4, 2)
FEEDFORWARD = (512, 768, 1024, 1536, 1024, 768)
HEADS = (4, 4, 4, 8, 4, 4)
KERNEL = (31, 31, 15, 15, 15, 31)
QUERY_HEAD, VALUE_HEAD, POS_HEAD, POS_DIM = 32, 12, 4, 48
DECODER_DIM = JOINER_DIM = 512
CHUNK, LEFT_CONTEXT = 16, 128


def swoosh_l(x):
    return F.softplus(x - 4.0) - 0.08 * x - 0.035


def swoosh_r(x):
    return F.softplus(x - 1.0) - 0.08 * x - 0.313261687


class BiasNorm(nn.Module):
    """Divide by the root mean square about a learned bias, times a learned scale."""

    def __init__(self, channels, channel_dim=-1):
        super().__init__()
        self.channel_dim = channel_dim
        self.log_scale = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        bias = self.bias
        for _ in range(self.channel_dim % x.ndim + 1, x.ndim):
            bias = bias.unsqueeze(-1)
        scale = torch.mean((x - bias) ** 2, dim=self.channel_dim, keepdim=True) ** -0.5
        return x * scale * self.log_scale.exp()


class ActivationAndLinear(nn.Module):
    """icefall's `ActivationDropoutAndLinear`, in a forward pass."""

    def __init__(self, n_in, n_out, activation):
        super().__init__()
        self.activation = activation
        self.weight = nn.Parameter(torch.randn(n_out, n_in) * n_in ** -0.5)
        self.bias = nn.Parameter(torch.zeros(n_out))

    def forward(self, x):
        return F.linear(self.activation(x), self.weight, self.bias)


# -- the convolutional front end ---------------------------------------------

class ConvNeXt(nn.Module):
    def __init__(self, channels, hidden_ratio=3, kernel_size=7):
        super().__init__()
        hidden = channels * hidden_ratio
        self.depthwise_conv = nn.Conv2d(channels, channels, kernel_size,
                                        groups=channels, padding=kernel_size // 2)
        self.pointwise_conv1 = nn.Conv2d(channels, hidden, 1)
        self.pointwise_conv2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        y = self.pointwise_conv1(self.depthwise_conv(x))
        return x + self.pointwise_conv2(swoosh_l(y))


class Conv2dSubsampling(nn.Module):
    """(frames, 80) at 100 a second in; (frames, 192) at 50 a second out."""

    def __init__(self, in_channels=FEATURES, out_channels=DIM[0]):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=(0, 1))
        self.conv2 = nn.Conv2d(8, 32, 3, stride=2)
        self.conv3 = nn.Conv2d(32, 128, 3, stride=(1, 2))
        self.convnext = ConvNeXt(128)
        out_width = (((in_channels - 1) // 2) - 1) // 2
        self.out = nn.Linear(out_width * 128, out_channels)
        self.out_norm = BiasNorm(out_channels)

    def forward(self, x):
        x = x.unsqueeze(1)                     # (batch, 1, frames, features)
        x = swoosh_r(self.conv1(x))
        x = swoosh_r(self.conv2(x))
        x = swoosh_r(self.conv3(x))
        x = self.convnext(x)
        b, c, t, f = x.shape
        x = x.transpose(1, 2).reshape(b, t, c * f)
        return self.out_norm(self.out(x))


# -- one Zipformer layer ------------------------------------------------------

def compact_rel_positions(length, dim):
    """`CompactRelPositionalEncoding`: one row per offset, -(length-1)..length-1."""
    x = torch.arange(-(length - 1), length).to(torch.float32).unsqueeze(1)
    freqs = 1 + torch.arange(dim // 2)
    compression = dim ** 0.5
    x = compression * x.sign() * ((x.abs() + compression).log() - math.log(compression))
    x = (x / (dim / (2.0 * math.pi))).atan()
    pe = torch.zeros(x.shape[0], dim)
    pe[:, 0::2] = (x * freqs).cos()
    pe[:, 1::2] = (x * freqs).sin()
    pe[:, -1] = 1.0
    return pe


class RelPositionMultiheadAttentionWeights(nn.Module):
    """Attention weights only, from queries, keys and relative positions."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.in_proj = nn.Linear(dim, (2 * QUERY_HEAD + POS_HEAD) * heads)
        self.linear_pos = nn.Linear(POS_DIM, heads * POS_HEAD, bias=False)

    def forward(self, x, pos_emb, attn_mask):
        t, b, _ = x.shape
        h, qd = self.heads, QUERY_HEAD
        x = self.in_proj(x)
        q = x[..., :qd * h].reshape(t, b, h, qd).permute(2, 1, 0, 3)
        k = x[..., qd * h:2 * qd * h].reshape(t, b, h, qd).permute(2, 1, 3, 0)
        p = x[..., 2 * qd * h:].reshape(t, b, h, POS_HEAD).permute(2, 1, 0, 3)
        scores = torch.matmul(q, k)
        pos = self.linear_pos(pos_emb).reshape(-1, 2 * t - 1, h, POS_HEAD)
        pos_scores = torch.matmul(p, pos.permute(2, 0, 3, 1))   # every offset
        # Relative to absolute: row i keeps the offsets that land on 0..t-1.
        rows = torch.arange(t - 1, -1, -1).unsqueeze(-1)
        index = (rows + torch.arange(t)).expand(h, b, t, t)
        scores = scores + torch.gather(pos_scores, 3, index)
        scores = scores.masked_fill(attn_mask, -1000)
        return scores.softmax(dim=-1)


class SelfAttention(nn.Module):
    """Apply weights computed elsewhere to values made here."""

    def __init__(self, dim, heads):
        super().__init__()
        self.in_proj = nn.Linear(dim, heads * VALUE_HEAD)
        self.out_proj = nn.Linear(heads * VALUE_HEAD, dim)

    def forward(self, x, attn_weights):
        t, b, _ = x.shape
        h = attn_weights.shape[0]
        x = self.in_proj(x).reshape(t, b, h, -1).permute(2, 1, 0, 3)
        x = torch.matmul(attn_weights, x).permute(2, 1, 0, 3).reshape(t, b, -1)
        return self.out_proj(x)


class FeedforwardModule(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.in_proj = nn.Linear(dim, hidden)
        self.out_proj = ActivationAndLinear(hidden, dim, swoosh_l)

    def forward(self, x):
        return self.out_proj(self.in_proj(x))


class NonlinAttention(nn.Module):
    """Attention with one head's weights, gated before and after."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.in_proj = nn.Linear(dim, hidden * 3)
        self.out_proj = nn.Linear(hidden, dim)

    def forward(self, x, attn_weights):
        t, b, _ = x.shape
        s, x, y = self.in_proj(x).chunk(3, dim=2)
        x = x * torch.tanh(s)
        h = attn_weights.shape[0]
        x = x.reshape(t, b, h, -1).permute(2, 1, 0, 3)
        x = torch.matmul(attn_weights, x).permute(2, 1, 0, 3).reshape(t, b, -1)
        return self.out_proj(x * y)


class ChunkCausalDepthwiseConv1d(nn.Module):
    """A causal half-width filter, plus a full-width one that stays in its chunk."""

    def __init__(self, channels, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.causal_conv = nn.Conv1d(channels, channels, (kernel_size + 1) // 2,
                                     groups=channels)
        self.chunkwise_conv = nn.Conv1d(channels, channels, kernel_size,
                                        groups=channels, padding=kernel_size // 2)
        self.chunkwise_conv_scale = nn.Parameter(torch.zeros(2, channels, kernel_size))

    def forward(self, x, chunk_size):
        b, c, t = x.shape
        left_pad = self.kernel_size // 2
        chunk_size = t if chunk_size > t else chunk_size
        x = F.pad(x, (left_pad, -t % chunk_size))
        x_causal = self.causal_conv(x[..., :left_pad + t])
        x_chunk = x[..., left_pad:]
        n = x_chunk.shape[2] // chunk_size
        x_chunk = x_chunk.reshape(b, c, n, chunk_size).permute(0, 2, 1, 3)
        x_chunk = self.chunkwise_conv(x_chunk.reshape(b * n, c, chunk_size))
        x_chunk = x_chunk * self.chunk_scale(chunk_size)
        x_chunk = x_chunk.reshape(b, n, c, chunk_size).permute(0, 2, 1, 3)
        return x_chunk.reshape(b, c, n * chunk_size)[..., :t] + x_causal

    def chunk_scale(self, chunk_size):
        left, right = self.chunkwise_conv_scale[0], self.chunkwise_conv_scale[1]
        if chunk_size < self.kernel_size:
            left, right = left[:, :chunk_size], right[:, -chunk_size:]
        else:
            pad = torch.zeros(left.shape[0], chunk_size - self.kernel_size)
            left, right = torch.cat((left, pad), -1), torch.cat((pad, right), -1)
        return 1.0 + (left + right)


class ConvolutionModule(nn.Module):
    def __init__(self, dim, kernel_size):
        super().__init__()
        self.in_proj = nn.Linear(dim, 2 * dim)
        self.depthwise_conv = ChunkCausalDepthwiseConv1d(dim, kernel_size)
        self.out_proj = ActivationAndLinear(dim, dim, swoosh_r)

    def forward(self, x, chunk_size):
        x, s = self.in_proj(x).chunk(2, dim=2)
        x = (x * torch.sigmoid(s)).permute(1, 2, 0)       # (batch, channels, time)
        x = self.depthwise_conv(x, chunk_size).permute(2, 0, 1)
        return self.out_proj(x)


class BypassModule(nn.Module):
    """Mix the layer's output with its input, per channel."""

    def __init__(self, dim):
        super().__init__()
        self.bypass_scale = nn.Parameter(torch.full((dim,), 0.5))

    def forward(self, src_orig, src):
        return src_orig + (src - src_orig) * self.bypass_scale


class Zipformer2EncoderLayer(nn.Module):
    def __init__(self, dim, heads, feedforward, kernel):
        super().__init__()
        self.bypass = BypassModule(dim)
        self.bypass_mid = BypassModule(dim)
        self.self_attn_weights = RelPositionMultiheadAttentionWeights(dim, heads)
        self.self_attn1 = SelfAttention(dim, heads)
        self.self_attn2 = SelfAttention(dim, heads)
        self.feed_forward1 = FeedforwardModule(dim, feedforward * 3 // 4)
        self.feed_forward2 = FeedforwardModule(dim, feedforward)
        self.feed_forward3 = FeedforwardModule(dim, feedforward * 5 // 4)
        self.nonlin_attention = NonlinAttention(dim, 3 * dim // 4)
        self.conv_module1 = ConvolutionModule(dim, kernel)
        self.conv_module2 = ConvolutionModule(dim, kernel)
        self.norm = BiasNorm(dim)

    def forward(self, src, pos_emb, attn_mask, chunk_size):
        src_orig = src
        attn_weights = self.self_attn_weights(src, pos_emb, attn_mask)
        src = src + self.feed_forward1(src)
        src = src + self.nonlin_attention(src, attn_weights[0:1])
        src = src + self.self_attn1(src, attn_weights)
        src = src + self.conv_module1(src, chunk_size)
        src = src + self.feed_forward2(src)
        src = self.bypass_mid(src_orig, src)
        src = src + self.self_attn2(src, attn_weights)
        src = src + self.conv_module2(src, chunk_size)
        src = src + self.feed_forward3(src)
        return self.bypass(src_orig, self.norm(src))


class Zipformer2Encoder(nn.Module):
    def __init__(self, dim, layers, heads, feedforward, kernel):
        super().__init__()
        self.register_buffer("pe", compact_rel_positions(2000, POS_DIM),
                             persistent=False)
        self.layers = nn.ModuleList(
            [Zipformer2EncoderLayer(dim, heads, feedforward, kernel)
             for _ in range(layers)])

    def forward(self, src, attn_mask, chunk_size):
        t = src.shape[0]
        middle = self.pe.shape[0] // 2
        pos_emb = self.pe[middle - t + 1:middle + t].unsqueeze(0)
        for layer in self.layers:
            src = layer(src, pos_emb, attn_mask, chunk_size)
        return src


class SimpleDownsample(nn.Module):
    """Average each group of `downsample` frames, with learned weights."""

    def __init__(self, downsample):
        super().__init__()
        self.downsample = downsample
        self.bias = nn.Parameter(torch.zeros(downsample))

    def forward(self, src):
        t, b, c = src.shape
        ds = self.downsample
        frames = (t + ds - 1) // ds
        if frames * ds > t:
            src = torch.cat((src, src[-1:].expand(frames * ds - t, b, c)), dim=0)
        weights = self.bias.softmax(dim=0).unsqueeze(-1).unsqueeze(-1)
        return (src.reshape(frames, ds, b, c) * weights).sum(dim=1)


class SimpleUpsample(nn.Module):
    """Repeat each frame `upsample` times."""

    def __init__(self, upsample):
        super().__init__()
        self.upsample = upsample

    def forward(self, src):
        t, b, c = src.shape
        src = src.unsqueeze(1).expand(t, self.upsample, b, c)
        return src.reshape(t * self.upsample, b, c)


class DownsampledZipformer2Encoder(nn.Module):
    def __init__(self, encoder, dim, downsample):
        super().__init__()
        self.downsample_factor = downsample
        self.downsample = SimpleDownsample(downsample)
        self.encoder = encoder
        self.upsample = SimpleUpsample(downsample)
        self.out_combiner = BypassModule(dim)

    def forward(self, src, attn_mask, chunk_size):
        src_orig = src
        ds = self.downsample_factor
        src = self.encoder(self.downsample(src), attn_mask[::ds, ::ds],
                           chunk_size // ds)
        src = self.upsample(src)[:src_orig.shape[0]]
        return self.out_combiner(src_orig, src)


def convert_num_channels(x, channels):
    if channels <= x.shape[-1]:
        return x[..., :channels]
    zeros = torch.zeros(*x.shape[:-1], channels - x.shape[-1])
    return torch.cat((x, zeros), dim=-1)


class Zipformer2(nn.Module):
    def __init__(self):
        super().__init__()
        encoders = []
        for dim, n, ds, ff, h, k in zip(DIM, LAYERS, DOWNSAMPLE, FEEDFORWARD,
                                        HEADS, KERNEL):
            encoder = Zipformer2Encoder(dim, n, h, ff, k)
            if ds != 1:
                encoder = DownsampledZipformer2Encoder(encoder, dim, ds)
            encoders.append(encoder)
        self.encoders = nn.ModuleList(encoders)
        self.downsample_output = SimpleDownsample(2)

    def attn_mask(self, t):
        """True where a frame may NOT look: later chunks, or too far back."""
        chunk = torch.arange(t) // CHUNK
        return (chunk > chunk.unsqueeze(-1)) | (
            chunk < chunk.unsqueeze(-1) - LEFT_CONTEXT // CHUNK)

    def forward(self, x):
        attn_mask = self.attn_mask(x.shape[0])
        outputs = []
        for dim, module in zip(DIM, self.encoders):
            x = module(convert_num_channels(x, dim), attn_mask, CHUNK)
            outputs.append(x)
        # The full 512 channels: the last stack's, then the extra channels of
        # each earlier, wider stack.
        pieces, width = [outputs[-1]], DIM[-1]
        for i in range(len(DIM) - 2, -1, -1):
            if DIM[i] > width:
                pieces.append(outputs[i][..., width:DIM[i]])
                width = DIM[i]
        return self.downsample_output(torch.cat(pieces, dim=-1))


# -- the transducer's other two parts -----------------------------------------

class Decoder(nn.Module):
    """Stateless: an embedding of the last two word pieces, mixed by a convolution."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, DECODER_DIM)
        self.conv = nn.Conv1d(DECODER_DIM, DECODER_DIM, CONTEXT,
                              groups=DECODER_DIM // 4, bias=False)

    def forward(self, y):
        x = self.embedding(y.clamp(min=0)) * (y >= 0).unsqueeze(-1)
        x = F.pad(x.permute(0, 2, 1), (CONTEXT - 1, 0))
        return F.relu(self.conv(x).permute(0, 2, 1))


class Joiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder_proj = nn.Linear(max(DIM), JOINER_DIM)
        self.decoder_proj = nn.Linear(DECODER_DIM, JOINER_DIM)
        self.output_linear = nn.Linear(JOINER_DIM, VOCAB)

    def forward(self, encoder_out, decoder_out):
        logit = self.encoder_proj(encoder_out) + self.decoder_proj(decoder_out)
        return self.output_linear(torch.tanh(logit))


class StreamingZipformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder_embed = Conv2dSubsampling()
        self.encoder = Zipformer2()
        self.decoder = Decoder()
        self.joiner = Joiner()

    def forward(self, features, tokens):
        x = self.encoder_embed(features).permute(1, 0, 2)    # (time, batch, 192)
        encoder_out = self.encoder(x).permute(1, 0, 2)       # (batch, time, 512)
        decoder_out = self.decoder(tokens)                   # (batch, tokens, 512)
        return self.joiner(encoder_out.unsqueeze(2), decoder_out.unsqueeze(1))


def build_streaming_zipformer():
    return StreamingZipformer()


def parameters():
    with torch.device("meta"):
        return sum(p.numel() for p in StreamingZipformer().parameters())


#: The pruned transducer loss's two extra projections (`simple_am_proj`,
#: `simple_lm_proj` in icefall's `model.py`): training only.
TRAINING_PROJECTIONS = 2 * (max(DIM) * VOCAB + VOCAB)
#: `Zipformer2EncoderLayer.bypass_scale` in icefall: one per channel per layer,
#: declared and never read.
UNREAD = sum(d * n for d, n in zip(DIM, LAYERS))


if __name__ == "__main__":
    print(f"{parameters():,} here; {parameters() + UNREAD + TRAINING_PROJECTIONS:,}"
          " with icefall's unread and training-only parameters")
