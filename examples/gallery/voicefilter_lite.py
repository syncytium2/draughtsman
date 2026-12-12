"""VoiceFilter-Lite, written out from its paper.

DRAWN FROM THE PAPER, NOT FROM CODE. Wang et al., "VoiceFilter-Lite: Streaming
Targeted Voice Separation for On-Device Speech Recognition", Interspeech 2020,
arXiv:2009.04323. We know of no code released by the authors.

WHAT IT DOES. It sits in front of a speech recognizer on a phone. Given the
features the recognizer would have read and a voiceprint of one person, it turns
down the parts that are not that person. It also says whether each frame holds
overlapped speech, which the system uses to decide how hard to filter.

WHAT THE PAPER STATES (sections 3.2, 3.4, 4.2 and 4.4), and this file follows:
  - three one-directional LSTM layers, then a fully connected layer with a
    sigmoid, whose output multiplies the input features;
  - no convolutions: "most of our models actually remove these CNN layers";
  - stacked filterbank features, 512 numbers per frame (four frames of 128);
  - the noise-type output: two further feedforward layers of 64 nodes;
  - 256 LSTM nodes, which the paper gives as the 2.2 MB version. Its other
    versions have 512 nodes.

WHAT THE PAPER LEAVES OPEN, and what was chosen here:
  - Voiceprint length. Not stated. 256, as in VoiceFilter. At one byte per weight
    that length also reproduces the paper's file sizes: 6.8 MB and 5.8 MB for the
    512-node versions and, with the noise-type output, 2.2 MB for this one.
    `MB` is read as 2**20 bytes, and this model's weights alone come to 2.15.
  - Where the voiceprint joins. Figure 1(b) draws it entering the LSTM; here it
    is joined to every frame before the first LSTM layer.
  - The noise-type output's activations, and its last layer. The paper gives two
    layers of 64 and a hinge loss for a two-way choice. ReLU after each, then one
    number per frame, is the plainest reading.
  - Normalization. Figure 1(b) shows a normalization box outside the trainable
    part and the text does not describe it. It is left out.
  - Frames per second. Not stated. Callers here pass 75 frames; no parameter
    depends on it.

NOT INCLUDED: the network that makes the voiceprint, the running average that
turns the noise-type output into a filtering strength, and the conversion to
8-bit weights. The weights are random.
"""

import torch
from torch import nn

N_FEATURES = 512
N_VOICEPRINT = 256
N_LSTM = 256
N_NOISE = 64


class VoiceFilterLite(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm1 = nn.LSTM(N_FEATURES + N_VOICEPRINT, N_LSTM, batch_first=True)
        self.lstm2 = nn.LSTM(N_LSTM, N_LSTM, batch_first=True)
        self.lstm3 = nn.LSTM(N_LSTM, N_LSTM, batch_first=True)
        self.mask = nn.Linear(N_LSTM, N_FEATURES)
        self.noise1 = nn.Linear(N_LSTM, N_NOISE)
        self.noise2 = nn.Linear(N_NOISE, N_NOISE)
        self.noise_out = nn.Linear(N_NOISE, 1)

    def forward(self, noisy, voiceprint):
        """noisy: (batch, frames, features). voiceprint: (batch, 256)."""
        v = voiceprint.unsqueeze(1).expand(-1, noisy.shape[1], -1)
        x, _ = self.lstm1(torch.cat([noisy, v], dim=2))
        x, _ = self.lstm2(x)
        x, _ = self.lstm3(x)
        enhanced = torch.sigmoid(self.mask(x)) * noisy
        n = torch.relu(self.noise1(x))
        n = torch.relu(self.noise2(n))
        return enhanced, self.noise_out(n)


def build_voicefilter_lite():
    return VoiceFilterLite()
