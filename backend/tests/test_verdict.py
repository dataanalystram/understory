import copy
import json

import pytest
from pydantic import ValidationError

from understory.verdict import Verdict, combine, json_schema, parse, try_parse

GOOD = {
    "verdict": "likely_false_positive", "confidence": 0.84, "land_use_2020": "agroforestry", "ndvi_trend": "stable",
    "change_date": None,
    "cues": [{"label": "Shade crowns over coffee rows", "kind": "shade_canopy", "year": 2019, "box": [0.3, 0.3, 0.6, 0.6]}],
    "reasoning_summary": "NDVI held near 0.82 and crowns are evenly spaced over a lighter crop layer.",
    "evidence_needed": [],
}


def v(**kw):
    d = copy.deepcopy(GOOD)
    d.update(kw)
    return d


def test_good_verdict_parses_from_fenced_text():
    out = parse("```json\n" + json.dumps(GOOD) + "\n```")
    assert out.verdict.value == "likely_false_positive"


@pytest.mark.parametrize("bad", [
    v(cues=[{"label": "x box", "kind": "clearing", "year": 2024, "box": [0.6, 0.3, 0.4, 0.5]}]),  # reversed box
    v(cues=[{"label": "tiny", "kind": "clearing", "year": 2024, "box": [0.5, 0.5, 0.51, 0.51]}]),  # too small
    v(verdict="real_clearing", change_date=None),  # clearing with no date
    v(verdict="real_clearing", change_date="2019"),  # before the cut-off
    v(change_date="2023"),  # FP with a post-2020 date
    v(cues=[]),  # decisive verdict, nothing pointed at
    v(confidence=1.4),
    v(reasoning_summary="This plot is compliant with the EUDR and can ship today."),
    v(extra_field=True),
])
def test_bad_verdicts_rejected(bad):
    with pytest.raises(ValidationError):
        Verdict.model_validate(bad)


def test_try_parse_reports_errors():
    assert try_parse("no json here")[0] is None
    assert try_parse("{not json}")[1]


def test_schema_has_contract_fields():
    sch = json_schema()
    for k in ("verdict", "confidence", "cues", "change_date", "evidence_needed"):
        assert k in sch["properties"]


def P(d):
    return Verdict.model_validate(d)


REAL = v(verdict="real_clearing", change_date="2023", confidence=0.88,
         cues=[{"label": "Bare soil", "kind": "clearing", "year": 2024, "box": [0.3, 0.3, 0.6, 0.6]}])


def test_self_consistency_rules():
    agree = combine([P(GOOD), P(v(confidence=0.8))])
    assert agree["final"] == "likely_false_positive" and agree["confidence"] == 0.8 and agree["agreed"]
    split = combine([P(GOOD), P(REAL)])
    assert split["final"] == "insufficient_evidence" and "disagreed" in split["rules"][0]
    broken = combine([P(GOOD), None])
    assert broken["final"] == "insufficient_evidence"
    low = combine([P(v(confidence=0.5)), P(v(confidence=0.7))])
    assert low["final"] == "insufficient_evidence" and "below" in low["rules"][0]
    assert combine([])["final"] == "insufficient_evidence"


def test_loss_guardrail_keeps_real_risk_red():
    out = combine([P(GOOD), P(GOOD)], loss_post2020_pct=31)
    assert out["final"] == "insufficient_evidence" and out["model_label"] == "likely_false_positive"
    assert "cannot clear it alone" in out["rules"][-1]
    assert combine([P(REAL), P(REAL)], loss_post2020_pct=31)["final"] == "real_clearing"
