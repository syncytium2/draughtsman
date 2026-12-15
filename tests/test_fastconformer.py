"""The streaming FastConformer's parameter count, against the checkpoint and the trace.

NVIDIA's released stt_en_fastconformer_hybrid_large_streaming_multi holds
114,773,474 numbers in its `model_weights.ckpt`. 20,960 of them are the
mel-spectrogram front end's fixed window and filterbank, which nothing trains and
`examples/gallery/fastconformer_streaming.py` leaves out; the rest, 114,752,514,
are what it draws.
"""

import json

import pytest

from conftest import ROOT

torch = pytest.importorskip(
    "torch", reason="tests/test_fastconformer.py needs torch — pip install -e '.[dev]'")

GALLERY = ROOT / "examples" / "gallery"
CHECKPOINT = 114_773_474  # every tensor in the released model_weights.ckpt
FRONT_END = 20_960        # preprocessor.featurizer.window (400) + fb (1 x 80 x 257)


@pytest.fixture
def fastconformer(monkeypatch):
    monkeypatch.syspath_prepend(str(GALLERY))
    import fastconformer_streaming
    return fastconformer_streaming


def test_the_count_is_the_checkpoints_less_its_fixed_front_end(fastconformer):
    assert fastconformer.parameters() == CHECKPOINT - FRONT_END


def test_the_count_matches_the_committed_trace(fastconformer):
    graph = json.loads(
        (GALLERY / "fastconformer" / "graph.json").read_text(encoding="utf-8"))
    assert fastconformer.parameters() == graph["model"]["params"]
