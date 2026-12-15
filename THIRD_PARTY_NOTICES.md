# Third-party notices

This repository is BSD-3-Clause. Some files in it are derived from software under
a different license, and this is where that is said.

## OpenAI Whisper — `examples/gallery/whisper_tiny.py`, `whisper_sizes.py` and `dicow.py`

[`examples/gallery/whisper_tiny.py`](examples/gallery/whisper_tiny.py) writes out
Whisper `tiny` in PyTorch so that the gallery has an encoder--decoder to trace. It
was written **following OpenAI's reference implementation**, not merely the
published dimensions, and the resemblance is not incidental: the module names
(`MultiHeadAttention`, `ResidualAttentionBlock`, `AudioEncoder`), the attribute
names (`attn_ln`, `cross_attn`, `mlp_ln`, `ln_post`, `positional_embedding`), the
`sinusoids()` helper and its signature, the key projection carrying no bias, and
the pre-norm residual pairs are all that implementation's.

[`examples/gallery/whisper_sizes.py`](examples/gallery/whisper_sizes.py) builds the
other sizes from the same blocks, with the sizes in OpenAI's released configurations.
[`examples/gallery/dicow.py`](examples/gallery/dicow.py) repeats those blocks at the
large-v3-turbo sizes. Everything said here covers both.

**What is not taken.** There is no tokenizer, no multilingual head, no timestamp
logic, no KV cache, no decoding loop and no weights -- the weights are random,
because the file exists to be *traced* rather than run. `sinusoids()` uses `math`
where the original uses numpy, because nothing else in this gallery imports numpy.

Upstream: <https://github.com/openai/whisper>. Its license, in full and unaltered:

```
MIT License

Copyright (c) 2022 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The MIT license asks that the notice above accompany copies and substantial
portions. Whether a reduced reimplementation for tracing is a substantial portion
is arguable, and this repository does not want the argument: the notice is here
either way, which costs nothing and settles it.

**This file travels with the source distribution.** The wheel contains
`src/draughtsman` only, so the derived file is not in it; the sdist carries the
whole tree, including `examples/`, and therefore carries this.

## SpeechBrain — `examples/gallery/ecapa_tdnn.py`

[`examples/gallery/ecapa_tdnn.py`](examples/gallery/ecapa_tdnn.py) writes out
ECAPA-TDNN in PyTorch, following `speechbrain/lobes/models/ECAPA_TDNN.py` by Hwidong
Na and the sizes in the released model `speechbrain/spkrec-ecapa-voxceleb`. The
block structure, the order of the layers, the reflected padding and the pooling are
that implementation's.

**The file was changed.** Plain `torch` modules replace SpeechBrain's wrappers, and
the length masks, unused options and training classifier are gone. No weights are
included.

Upstream: <https://github.com/speechbrain/speechbrain>, under the Apache License,
Version 2.0. The license is in full in
[`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt). Upstream had no `NOTICE` file
when this was written.

## TS-ASR-Whisper (DiCoW) — `examples/gallery/dicow.py`

[`examples/gallery/dicow.py`](examples/gallery/dicow.py) writes out DiCoW, Whisper
conditioned on a diarization, in PyTorch. The conditioning layers (`FDDT`, with a
scale and a shift per channel for each of four classes), where they sit (before
every encoder layer), and the CTC head (one attention layer, two convolutions that
halve the frame rate, a projection to the word pieces and a blank) follow
`src/models/dicow/encoder.py`, `FDDT.py` and `layers.py` at commit 4f100c0, and the
sizes follow the released `BUT-FIT/DiCoW_v1` configuration.

**What was changed.** Plain `torch` replaces the Hugging Face classes, the Whisper
blocks are OpenAI's (above), and the options the released model does not use,
training, decoding and initialization are gone. No weights are included; the
released weights are under CC BY 4.0 and none of them are used here.

Upstream: <https://github.com/BUTSpeechFIT/TS-ASR-Whisper>, Copyright 2025 BUT
Speech@FIT, under the Apache License, Version 2.0. The license is in full in
[`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt). Upstream had no `NOTICE` file
when this was written.

## icefall (streaming Zipformer) — `examples/gallery/zipformer_streaming.py`

[`examples/gallery/zipformer_streaming.py`](examples/gallery/zipformer_streaming.py)
writes out icefall's streaming Zipformer transducer in PyTorch. The module names and
their structure (`Zipformer2`, `Zipformer2EncoderLayer`, `BypassModule`,
`SimpleDownsample`, `NonlinAttention`, `ChunkCausalDepthwiseConv1d`, `BiasNorm`,
the Swoosh activations, `Conv2dSubsampling` with its `ConvNeXt`, the stateless
`Decoder` and the `Joiner`) and the order of every step follow
`egs/librispeech/ASR/zipformer/` at commit cfa0f4e, with the sizes in its `train.py`.

**What was changed.** It is one file of plain `torch`. The training-only modules
(`Balancer`, `Whiten`, `ScaleGrad`, dropouts, skip rates), chunk-by-chunk decoding
with caches, the loss and its two projections, and a parameter the forward pass never
reads are gone. No weights are included.

Upstream: <https://github.com/k2-fsa/icefall>, under the Apache License, Version 2.0.
The license is in full in [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt).
Upstream had no `NOTICE` file when this was written.

## NVIDIA NeMo (streaming FastConformer) — `examples/gallery/fastconformer_streaming.py`

[`examples/gallery/fastconformer_streaming.py`](examples/gallery/fastconformer_streaming.py)
writes out NeMo's cache-aware streaming FastConformer hybrid in PyTorch. The module
names and their structure (`ConvSubsampling` with causal depthwise-striding
convolutions, `ConformerEncoder`, `ConformerLayer`, `ConformerFeedForward`,
`RelPositionMultiHeadAttention` with its relative shift, `ConformerConvolution`
with `CausalConv1D`, `RelPositionalEncoding`, `RNNTDecoder`, `RNNTJoint` and
`ConvASRDecoder`) and the order of every step follow NeMo at commit 2972184, with
the sizes in the `model_config.yaml` of the released
`nvidia/stt_en_fastconformer_hybrid_large_streaming_multi`.

**What was changed.** It is one file of plain `torch`. Dropout, spec augmentation,
the padding masks, the mel-spectrogram front end, chunk-by-chunk inference with
caches, decoding and the loss are gone. No weights are included.

Upstream: <https://github.com/NVIDIA/NeMo>, Copyright NVIDIA CORPORATION, under the
Apache License, Version 2.0. The license is in full in
[`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt). Upstream had no `NOTICE` file
when this was written.

## pyannote.audio and asteroid-filterbanks — `examples/gallery/pyannote_segmentation.py`

[`examples/gallery/pyannote_segmentation.py`](examples/gallery/pyannote_segmentation.py)
writes out pyannote's speaker segmentation model in PyTorch. The order of the layers
and their sizes follow `PyanNet.py` and `sincnet.py` in pyannote.audio 3.1.1, by Hervé
Bredin. The arithmetic that turns band edges into filters follows `ParamSincFB` in
asteroid-filterbanks, which that code calls.

**What was changed.** Both are rewritten as one file of plain `torch`. pyannote's
model and task classes, its options and its dropout are gone. No weights are included.

Upstream: <https://github.com/pyannote/pyannote-audio>. Its license, in full and
unaltered:

```
MIT License

Copyright (c) 2020 CNRS

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Upstream: <https://github.com/asteroid-team/asteroid-filterbanks>, under the same MIT
License text, with this notice:

```
MIT License

Copyright (c) 2019 Pariente Manuel
```
