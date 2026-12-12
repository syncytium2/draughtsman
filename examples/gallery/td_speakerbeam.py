"""Time-domain SpeakerBeam, written out from its paper.

DRAWN FROM PAPERS, NOT FROM CODE. Delcroix et al., "Improving speaker
discrimination of target speech extraction with time-domain SpeakerBeam", ICASSP
2020, arXiv:2001.08378. It builds on Conv-TasNet, and the layers it does not
describe are taken from the version of that paper whose symbols it uses: Luo and
Mesgarani, arXiv:1809.07454v1. The authors' code is public to read but under an
evaluation license that forbids passing it on, so it was not opened for this file.

THIS IS NOT THE ORIGINAL SPEAKERBEAM. The original (Zmolikova et al. 2019,
doi:10.1109/JSTSP.2019.2922820) works on spectrograms with two-directional LSTMs.
This later version, by an overlapping group of authors, works on the waveform with
convolutions.

WHAT IT DOES. Given a recording of several people and a separate clip of one of
them, it returns that person's voice. Unlike VoiceFilter, the part that listens to
the clip is inside the model and trained with the rest.

WHAT THE PAPER STATES, and this file follows:
  - N=256, L=20, B=256, H=512, P=3, X=8, R=4 in Conv-TasNet's notation, at 8 kHz:
    256 waveform filters of 20 samples; 4 blocks of 8 layers; in each layer,
    256 channels widened to 512 and filters of 3 with spacing 1, 2, 4 ... 128;
  - an adaptation layer between the first and second blocks that multiplies the
    signal by a summary of the clip;
  - the clip's own network: an encoder and a single block, averaged over time;
  - a mask multiplied onto the encoder's output, then a decoder (Figure 1(a)).

WHAT IT LEAVES OPEN, and what was chosen here:
  - Summary length. Not stated. Multiplying it onto 256 channels needs 256.
  - What precedes the clip network's block. The same normalization and 1x1
    convolution as the main network, since the paper calls the two similar.
  - The mask's last step. Conv-TasNet uses a softmax across speakers, which means
    nothing with one output. A sigmoid is used.
  - Skip connections. Neither the hyperparameters above nor version 1 of the
    Conv-TasNet paper has them, so there are none.
  - Encoder step. 10 samples, Conv-TasNet's 50% overlap.
  - Clip lengths. Callers here pass 4 s of mixture and 5 s of clip. No parameter
    depends on either.

CHECKED. Without the clip network, and with two outputs in place of one, these
layers have 8.8 M parameters, the figure Conv-TasNet's paper gives for the same
settings. The TD-SpeakerBeam paper gives no total of its own.

NOT INCLUDED: the microphone-array version and the speaker-identification layer
used only in training. The weights are random.
"""

import torch
from torch import nn

N, L, B, H, P, X, R = 256, 20, 256, 512, 3, 8, 4


class Layer(nn.Module):
    """Widen, filter each channel along time, narrow, and add the input back."""

    def __init__(self, dilation):
        super().__init__()
        self.widen = nn.Conv1d(B, H, 1)
        self.act1 = nn.PReLU()
        self.norm1 = nn.GroupNorm(1, H)     # one group: "global layer norm"
        self.filter = nn.Conv1d(H, H, P, dilation=dilation,
                                padding=dilation * (P - 1) // 2, groups=H)
        self.act2 = nn.PReLU()
        self.norm2 = nn.GroupNorm(1, H)
        self.narrow = nn.Conv1d(H, B, 1)

    def forward(self, x):
        y = self.norm1(self.act1(self.widen(x)))
        y = self.norm2(self.act2(self.filter(y)))
        return x + self.narrow(y)


def block():
    return nn.Sequential(*[Layer(2 ** i) for i in range(X)])


class Front(nn.Module):
    """Normalize each frame over its channels, then a 1x1 convolution."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(N)
        self.mix = nn.Conv1d(N, B, 1)

    def forward(self, w):
        return self.mix(self.norm(w.transpose(1, 2)).transpose(1, 2))


class TDSpeakerBeam(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv1d(1, N, L, stride=L // 2, bias=False)
        self.front = Front()
        self.blocks = nn.ModuleList([block() for _ in range(R)])
        self.mask = nn.Conv1d(B, N, 1)
        self.decoder = nn.ConvTranspose1d(N, 1, L, stride=L // 2, bias=False)

        self.clip_encoder = nn.Conv1d(1, N, L, stride=L // 2, bias=False)
        self.clip_front = Front()
        self.clip_block = block()

    def forward(self, mixture, clip):
        """Both (batch, 1, samples). Returns (batch, 1, samples)."""
        c = torch.relu(self.clip_encoder(clip))
        summary = self.clip_block(self.clip_front(c)).mean(dim=2, keepdim=True)

        w = torch.relu(self.encoder(mixture))
        x = self.blocks[0](self.front(w)) * summary
        for b in self.blocks[1:]:
            x = b(x)
        return self.decoder(w * torch.sigmoid(self.mask(x)))


def build_td_speakerbeam():
    return TDSpeakerBeam()
