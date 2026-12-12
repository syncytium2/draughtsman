"""VoiceFilter, written out from its paper.

DRAWN FROM THE PAPER, NOT FROM CODE. Wang et al., "VoiceFilter: Targeted Voice
Separation by Speaker-Conditioned Spectrogram Masking", Interspeech 2019,
arXiv:1810.04826. We know of no code released by the authors. Unofficial
reimplementations exist; none was read or copied for this file.

WHAT IT DOES. Given a recording of several people and a voiceprint of one of
them, it predicts how much of each spectrogram cell to keep, so that what is left
is mostly that person.

WHAT THE PAPER STATES (section 2.2 and Table 1), and this file follows:
  - eight conv layers, with the widths, dilations and filter counts in CONVS;
  - the 256-number voiceprint joined to the last conv output at every time frame,
    after the convs and before the LSTM;
  - one LSTM layer of 400 nodes, then two fully connected layers of 600;
  - ReLU after every layer except the last, which is a sigmoid;
  - the result is a soft mask, multiplied onto the noisy magnitude spectrogram.

WHAT THE PAPER LEAVES OPEN, and what was chosen here:
  - Spectrogram height. Never stated. The last layer has 600 nodes and its output
    multiplies the spectrogram cell by cell, so the height must be 600. That is an
    inference, and the LSTM's input width, hence most of the parameter count,
    rests on it.
  - Frames per second. Never stated. Training segments are 3 s; callers here pass
    300 frames, a 10 ms step. No parameter depends on it.
  - Padding. Not stated. "Same" padding, because the mask needs one output frame
    per input frame.
  - LSTM direction. The paper tests both. This is the one-directional version;
    the paper's two-directional version had the lower error on noisy speech.
  - ReLU on the LSTM. The paper's sentence covers "each" layer. A standard LSTM
    is used, with its own tanh and sigmoid gates and no ReLU added after it.
  - Normalization. None is mentioned, so there is none here.

NOT INCLUDED: the network that makes the voiceprint, which is trained separately
and arrives here as an input, and the conversion to and from audio. The weights
are random: this draws the architecture, not the trained model.
"""

import torch
from torch import nn

N_FREQ = 600
N_VOICEPRINT = 256
N_LSTM = 400
N_FC = 600

#: Table 1: (width in time, width in frequency), dilation in time, filters.
#: Dilation in frequency is 1 throughout.
CONVS = [
    ((1, 7), 1, 64),
    ((7, 1), 1, 64),
    ((5, 5), 1, 64),
    ((5, 5), 2, 64),
    ((5, 5), 4, 64),
    ((5, 5), 8, 64),
    ((5, 5), 16, 64),
    ((1, 1), 1, 8),
]


class VoiceFilter(nn.Module):
    def __init__(self):
        super().__init__()
        layers, channels = [], 1
        for (t, f), dilation, filters in CONVS:
            layers += [
                nn.Conv2d(channels, filters, (t, f), dilation=(dilation, 1),
                          padding=((t - 1) // 2 * dilation, (f - 1) // 2)),
                nn.ReLU(),
            ]
            channels = filters
        self.convs = nn.Sequential(*layers)
        self.lstm = nn.LSTM(channels * N_FREQ + N_VOICEPRINT, N_LSTM,
                            batch_first=True)
        self.fc1 = nn.Linear(N_LSTM, N_FC)
        self.fc2 = nn.Linear(N_FC, N_FREQ)

    def forward(self, noisy, voiceprint):
        """noisy: (batch, frames, frequencies). voiceprint: (batch, 256)."""
        x = self.convs(noisy.unsqueeze(1))
        x = x.transpose(1, 2).flatten(2)            # every frame, its features in a row
        v = voiceprint.unsqueeze(1).expand(-1, noisy.shape[1], -1)
        x, _ = self.lstm(torch.cat([x, v], dim=2))
        mask = torch.sigmoid(self.fc2(torch.relu(self.fc1(x))))
        return mask * noisy


def build_voicefilter():
    return VoiceFilter()
