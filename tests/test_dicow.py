"""DiCoW's parameter count, against the released model and the committed trace.

`BUT-FIT/DiCoW_v1` on Hugging Face reports 891,983,360 parameters. That total
includes Whisper's audio positions, which the checkpoint stores and
`examples/gallery/dicow.py` computes, so the two counts differ by exactly that
table: 1,500 positions of 1,280 numbers.
"""

import json

import pytest

from conftest import ROOT

torch = pytest.importorskip(
    "torch", reason="tests/test_dicow.py needs torch — pip install -e '.[dev]'")

GALLERY = ROOT / "examples" / "gallery"
RELEASED = 891_983_360  # BUT-FIT/DiCoW_v1, safetensors total


@pytest.fixture
def dicow(monkeypatch):
    monkeypatch.syspath_prepend(str(GALLERY))
    import dicow
    return dicow


def test_the_count_plus_the_audio_positions_is_the_released_size(dicow):
    assert dicow.parameters() + dicow.N_AUDIO_CTX * dicow.WIDTH == RELEASED


def test_the_count_matches_the_committed_trace(dicow):
    graph = json.loads((GALLERY / "dicow" / "graph.json").read_text(encoding="utf-8"))
    assert dicow.parameters() == graph["model"]["params"]
