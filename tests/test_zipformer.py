"""The streaming Zipformer's parameter count, against icefall's and the trace.

icefall's results page gives 66,110,931 parameters for its streaming LibriSpeech
Zipformer. `examples/gallery/zipformer_streaming.py` draws 65,592,171 of them: the
rest are two projections used only by the pruned transducer loss in training, and
a `bypass_scale` per layer that icefall declares and its forward pass never reads.
"""

import json

import pytest

from conftest import ROOT

torch = pytest.importorskip(
    "torch", reason="tests/test_zipformer.py needs torch — pip install -e '.[dev]'")

GALLERY = ROOT / "examples" / "gallery"
PUBLISHED = 66_110_931  # icefall, egs/librispeech/ASR/RESULTS.md, streaming zipformer


@pytest.fixture
def zipformer(monkeypatch):
    monkeypatch.syspath_prepend(str(GALLERY))
    import zipformer_streaming
    return zipformer_streaming


def test_the_count_plus_what_is_not_drawn_is_icefalls(zipformer):
    assert zipformer.TRAINING_PROJECTIONS == 513_000
    assert zipformer.UNREAD == 5_760
    total = zipformer.parameters() + zipformer.TRAINING_PROJECTIONS + zipformer.UNREAD
    assert total == PUBLISHED


def test_the_count_matches_the_committed_trace(zipformer):
    graph = json.loads(
        (GALLERY / "zipformer" / "graph.json").read_text(encoding="utf-8"))
    assert zipformer.parameters() == graph["model"]["params"]
