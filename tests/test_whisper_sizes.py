"""The gallery README's table of Whisper sizes, recomputed.

The figures draw one size and the table vouches for the rest, so the table is the
only place those numbers are stated. Each row is compared with the definition it
describes, and the parameters are counted by building the model.
"""

import json
import re

import pytest

from conftest import ROOT

torch = pytest.importorskip(
    "torch",
    reason="tests/test_whisper_sizes.py needs torch — pip install -e '.[dev]'")

GALLERY = ROOT / "examples" / "gallery"


@pytest.fixture
def sizes(monkeypatch):
    monkeypatch.syspath_prepend(str(GALLERY))
    import whisper_sizes
    return whisper_sizes


def _table():
    text = (GALLERY / "README.md").read_text(encoding="utf-8")
    section = text.split("### Whisper's sizes", 1)[1].split("\n### ", 1)[0]
    rows = re.findall(r"^\| ([a-z][\w-]*) \| (\d.*) \|$", section, re.M)
    return {name: [int(c.replace(",", "")) for c in cells.split(" | ")]
            for name, cells in rows}


def test_every_row_is_what_the_code_builds(sizes):
    expected = {}
    for name, (bands, width, heads, enc, dec, _vocab) in sizes.SIZES.items():
        expected[name] = [sizes.parameters(name), width, heads, enc, dec, bands]
    assert _table() == expected


@pytest.mark.parametrize("size,model", [("tiny", "whisper"), ("small", "whisper_small")])
def test_the_count_matches_the_committed_trace(sizes, size, model):
    graph = json.loads((GALLERY / model / "graph.json").read_text(encoding="utf-8"))
    assert sizes.parameters(size) == graph["model"]["params"]
