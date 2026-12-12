"""ECAPA-TDNN, as SpeechBrain releases it.

DERIVED FROM SPEECHBRAIN, WHICH IS APACHE-2.0-LICENSED, AND CHANGED.
<https://github.com/speechbrain/speechbrain>, `speechbrain/lobes/models/
ECAPA_TDNN.py`, by Hwidong Na. The license is in `LICENSES/Apache-2.0.txt` and the
notice in `THIRD_PARTY_NOTICES.md`; the rest of this repository is BSD-3-Clause.
The block structure, the order of convolution, ReLU and batch norm, the reflected
padding and the pooling are that implementation's.

WHAT IT DOES. It turns a few seconds of one person's speech into 192 numbers, a
voiceprint, that come out close together for the same voice and far apart for
different ones.

WHICH ONE THIS IS. The architecture is Desplanques et al., "ECAPA-TDNN: Emphasized
Channel Attention, Propagation and Aggregation in TDNN Based Speaker
Verification", Interspeech 2020, arXiv:2005.07143. The sizes are those of the
released model `speechbrain/spkrec-ecapa-voxceleb` (its `hyperparams.yaml`), and
they are NOT the paper's: the paper's 1024-channel model has 14.7 M parameters.
The release joins the three blocks into 3072 channels where the paper uses 1536.

WHAT WAS CHANGED. Plain `torch` modules replace SpeechBrain's wrappers. The length
masks are gone, since a single unpadded clip needs none, so the first mean and
standard deviation are over every frame. Unused options are gone.

NOT INCLUDED: the classifier that names one of 7,205 training speakers. It ships
beside the model, is used only in training, and holds about 1.4 M parameters.
The weights are random: this draws the architecture, not the trained model.
"""

import torch
from torch import nn

N_MELS = 80
WIDTH = 1024
JOINED = 3072
SCALE = 8               # groups each Res2Net step splits the channels into
BOTTLENECK = 128        # inside the channel gate, and inside the attention
N_VOICEPRINT = 192
EPS = 1e-12


def conv(n_in, n_out, kernel=1, dilation=1):
    if kernel == 1:
        return nn.Conv1d(n_in, n_out, 1)
    return nn.Conv1d(n_in, n_out, kernel, dilation=dilation,
                     padding=dilation * (kernel - 1) // 2, padding_mode="reflect")


class TDNNBlock(nn.Module):
    """Convolution over time, ReLU, batch norm, in that order."""

    def __init__(self, n_in, n_out, kernel=1, dilation=1):
        super().__init__()
        self.conv = conv(n_in, n_out, kernel, dilation)
        self.norm = nn.BatchNorm1d(n_out)

    def forward(self, x):
        return self.norm(torch.relu(self.conv(x)))


class Res2NetBlock(nn.Module):
    """Split the channels into groups; each group also hears the one before it."""

    def __init__(self, width, kernel, dilation):
        super().__init__()
        part = width // SCALE
        self.blocks = nn.ModuleList(
            [TDNNBlock(part, part, kernel, dilation) for _ in range(SCALE - 1)])

    def forward(self, x):
        parts = torch.chunk(x, SCALE, dim=1)
        out = [parts[0], self.blocks[0](parts[1])]
        for block, part in zip(self.blocks[1:], parts[2:]):
            out.append(block(part + out[-1]))
        return torch.cat(out, dim=1)


class SEBlock(nn.Module):
    """Average each channel over the clip, then decide how much of it to keep."""

    def __init__(self, width):
        super().__init__()
        self.conv1 = conv(width, BOTTLENECK)
        self.conv2 = conv(BOTTLENECK, width)

    def forward(self, x):
        s = x.mean(dim=2, keepdim=True)
        s = torch.sigmoid(self.conv2(torch.relu(self.conv1(s))))
        return s * x


class SERes2NetBlock(nn.Module):
    def __init__(self, width, kernel, dilation):
        super().__init__()
        self.tdnn1 = TDNNBlock(width, width)
        self.res2net = Res2NetBlock(width, kernel, dilation)
        self.tdnn2 = TDNNBlock(width, width)
        self.se = SEBlock(width)

    def forward(self, x):
        return self.se(self.tdnn2(self.res2net(self.tdnn1(x)))) + x


def weighted_stats(x, w):
    mean = (w * x).sum(dim=2)
    var = (w * (x - mean.unsqueeze(2)).pow(2)).sum(dim=2)
    return mean, torch.sqrt(var.clamp(EPS))


class AttentiveStatisticsPooling(nn.Module):
    """Weigh every frame, separately for each channel, then take mean and spread."""

    def __init__(self, width):
        super().__init__()
        self.tdnn = TDNNBlock(width * 3, BOTTLENECK)
        self.conv = conv(BOTTLENECK, width)

    def forward(self, x):
        frames = x.shape[2]
        mean, std = weighted_stats(x, 1.0 / frames)
        context = torch.cat([x, mean.unsqueeze(2).repeat(1, 1, frames),
                             std.unsqueeze(2).repeat(1, 1, frames)], dim=1)
        w = torch.softmax(self.conv(torch.tanh(self.tdnn(context))), dim=2)
        mean, std = weighted_stats(x, w)
        return torch.cat([mean, std], dim=1).unsqueeze(2)


class ECAPATDNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = TDNNBlock(N_MELS, WIDTH, kernel=5)
        self.blocks = nn.ModuleList(
            [SERes2NetBlock(WIDTH, 3, dilation) for dilation in (2, 3, 4)])
        self.join = TDNNBlock(WIDTH * 3, JOINED)
        self.pool = AttentiveStatisticsPooling(JOINED)
        self.pool_norm = nn.BatchNorm1d(JOINED * 2)
        self.out = conv(JOINED * 2, N_VOICEPRINT)

    def forward(self, mel):
        """mel: (batch, mel bands, frames)."""
        x = self.first(mel)
        outs = []
        for block in self.blocks:
            x = block(x)
            outs.append(x)
        x = self.pool(self.join(torch.cat(outs, dim=1)))
        return self.out(self.pool_norm(x)).squeeze(2)


def build_ecapa():
    return ECAPATDNN()
