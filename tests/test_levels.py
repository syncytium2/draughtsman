"""A model drawn at three levels of detail, all from one trace.

`simple.json` is the fewest boxes that still account for every operation,
`spec.json` is the gallery figure, and `detailed.json` draws layer by layer. They
share one `graph.json`, so they cannot disagree about a number -- but nothing
else in the suite looks at the outer two: `conftest.EXAMPLES` knows a model by
its `spec.json`, so the staleness, coverage and type checks never see a sibling
spec. This file is those checks, for every model that has the extra levels.
"""

import json
import re

import pytest

from conftest import ROOT
from draughtsman.check import check
from draughtsman.facts import Graph
from draughtsman.render import render
from draughtsman.spec import load

GALLERY = ROOT / "examples" / "gallery"
OUTER = ("simple", "detailed")
MODELS = sorted({p.parent.name for lv in OUTER for p in GALLERY.glob(f"*/{lv}.json")})

#: The column the levels are drawn for, in CSS px.
COLUMN = 700

CASES = [(m, lv) for m in MODELS for lv in OUTER]
IDS = [f"{m}-{lv}" for m, lv in CASES]


def _doc(model, level):
    return json.loads((GALLERY / model / f"{level}.json").read_text(encoding="utf-8"))


def _graph(model):
    return Graph(json.loads((GALLERY / model / "graph.json").read_text(encoding="utf-8")))


def test_there_is_something_here_to_check():
    """An empty glob would collect nothing below and read as all clear."""
    assert MODELS


@pytest.mark.parametrize("model", MODELS)
def test_a_model_with_one_outer_level_has_all_three(model):
    missing = [lv for lv in (*OUTER, "spec")
               if not (GALLERY / model / f"{lv}.json").is_file()]
    assert not missing, f"{model} is missing {missing}"


@pytest.mark.parametrize("model,level", CASES, ids=IDS)
def test_the_committed_figure_is_current(model, level):
    svg = GALLERY / model / f"{level}.svg"
    assert render(load(_doc(model, level)), _graph(model)) == \
        svg.read_text(encoding="utf-8"), (
            f"{svg.relative_to(ROOT)} is stale -- render it again and commit it")


@pytest.mark.parametrize("model,level", CASES, ids=IDS)
def test_every_operation_is_drawn_and_the_type_floor_holds(model, level):
    """Simple means fewer boxes, never fewer operations."""
    doc = _doc(model, level)
    assert doc["output"]["width"] == f"{COLUMN}px"
    assert doc["graph"] == "graph.json"
    result = check(load(doc), _graph(model))
    assert result.errors == []
    assert result.counts.exactly_once == result.counts.traced


@pytest.mark.parametrize("model,level", CASES, ids=IDS)
def test_it_fits_the_column_without_being_scaled_down(model, level):
    svg = (GALLERY / model / f"{level}.svg").read_text(encoding="utf-8")
    assert float(re.search(r'viewBox="0 0 ([\d.]+) ', svg).group(1)) <= COLUMN


@pytest.mark.parametrize("model", MODELS)
def test_each_level_draws_more_than_the_one_before(model):
    n = [len(_doc(model, lv)["stages"]) for lv in ("simple", "spec", "detailed")]
    assert n[0] < n[1] < n[2], f"{model} draws {n} stages, simplest first"
