"""pyannote's speaker segmentation model, written out in plain PyTorch.

DERIVED FROM pyannote.audio 3.1.1 (MIT): `PyanNet.py` and `sincnet.py`, by Herve
Bredin, and from `ParamSincFB` in asteroid-filterbanks (MIT), which the first
layer uses. See THIRD_PARTY_NOTICES.md.

WHAT IT DOES. Given ten seconds of audio, it says about 59 times a second who is
talking: nobody, one of up to three people, or two of them at once. It does not
know who they are. The numbering starts afresh with every ten seconds, and other
parts of the system match the pieces up.

SIZES. The released model `pyannote/segmentation-3.0` sits behind a sign-up form
and was not downloaded. The sizes come from what is public:
  - Bredin and Laurent 2021 (arXiv:2104.04045): first-layer step of 10 samples,
    four two-directional LSTM layers of 128, two fully connected layers of 128,
    1.5 M parameters, 1.4 M of them in the LSTM;
  - Plaquet and Bredin 2023 (arXiv:2310.13025): "the exact same architecture",
    with 7 output classes in place of one output per speaker;
  - the model's public card: 10 s of audio at 16 kHz, 7 classes.
The released weight file is 5,905,440 bytes. This model's weights are 5,893,060
bytes at four bytes each, which leaves 12 kB for the file's own bookkeeping. With
the code's default of two LSTM layers it would be 2.7 MB, so it is four.

WHAT WAS CHANGED. One file of plain `torch`, without pyannote's model and task
classes. The LSTM is the same four-layer module. Dropout is left out, because it
does nothing outside training. The weights are random.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

SAMPLE_RATE = 16000
N_CLASSES = 7


class SincFilters(nn.Module):
    """Band-pass filters, each described by two learned numbers.

    Only the lower edge and the width of each band are learned. The 251 values of
    each filter are computed from them. Every band gets two filters, a cosine and
    a sine one.
    """

    def __init__(self, filters=80, width=251, stride=10, min_low=50, min_band=50):
        super().__init__()
        self.stride, self.min_low, self.min_band = stride, min_low, min_band
        half = width // 2
        to_mel = lambda hz: 2595 * math.log10(1 + hz / 700)
        top = SAMPLE_RATE / 2 - (min_low + min_band)
        mel = torch.linspace(to_mel(30), to_mel(top), filters // 2 + 1)
        hz = 700 * (10 ** (mel / 2595) - 1)
        self.low = nn.Parameter(hz[:-1].view(-1, 1))
        self.band = nn.Parameter((hz[1:] - hz[:-1]).view(-1, 1))
        self.register_buffer(
            "window", torch.hamming_window(width, periodic=False)[:half])
        self.register_buffer(
            "time", 2 * math.pi * torch.arange(-half, 0.0).view(1, -1) / SAMPLE_RATE)

    def forward(self, x):
        low = self.min_low + self.low.abs()
        high = (low + self.min_band + self.band.abs()).clamp(
            self.min_low, SAMPLE_RATE / 2)
        band = high - low
        a, b = low @ self.time, high @ self.time
        half_time = self.time / 2
        left = (b.sin() - a.sin()) / half_time * self.window
        cosine = torch.cat([left, 2 * band, left.flip(1)], dim=1)
        left = (a.cos() - b.cos()) / half_time * self.window
        sine = torch.cat([left, torch.zeros_like(band), -left.flip(1)], dim=1)
        filters = torch.cat([cosine / (2 * band), sine / (2 * band)], dim=0)
        return F.conv1d(x, filters.unsqueeze(1), stride=self.stride)


class PyanNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm0 = nn.InstanceNorm1d(1, affine=True)
        self.sinc = SincFilters()
        self.norm1 = nn.InstanceNorm1d(80, affine=True)
        self.conv2 = nn.Conv1d(80, 60, 5)
        self.norm2 = nn.InstanceNorm1d(60, affine=True)
        self.conv3 = nn.Conv1d(60, 60, 5)
        self.norm3 = nn.InstanceNorm1d(60, affine=True)
        self.lstm = nn.LSTM(60, 128, num_layers=4, bidirectional=True,
                            batch_first=True)
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, 128)
        self.classifier = nn.Linear(128, N_CLASSES)

    def forward(self, audio):
        """audio: (batch, 1, samples). Returns (batch, frames, 7) log-probabilities."""
        x = self.sinc(self.norm0(audio)).abs()
        x = F.leaky_relu(self.norm1(F.max_pool1d(x, 3)))
        x = F.leaky_relu(self.norm2(F.max_pool1d(self.conv2(x), 3)))
        x = F.leaky_relu(self.norm3(F.max_pool1d(self.conv3(x), 3)))
        x, _ = self.lstm(x.transpose(1, 2))
        x = F.leaky_relu(self.fc1(x))
        x = F.leaky_relu(self.fc2(x))
        return F.log_softmax(self.classifier(x), dim=-1)


def build_pyannote_segmentation():
    return PyanNet()
