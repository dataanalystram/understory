"""The verdict contract Nemotron must return, plus the self-consistency and guardrail rules.

The model never decides compliance. It can only say a flag looks like a false positive,
looks like real post-2020 clearing, or that the evidence is not enough.
"""
from __future__ import annotations

import json
import re
from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

CUTOFF_YEAR = 2020  # EUDR cut-off date: 31 December 2020
BANNED = re.compile(r"\b(compliant|compliance (is )?confirmed|deforestation[- ]free|certif(y|ied))\b", re.I)


class Label(str, Enum):
    likely_false_positive = "likely_false_positive"
    real_clearing = "real_clearing"
    insufficient_evidence = "insufficient_evidence"


class CueKind(str, Enum):
    shade_canopy = "shade_canopy"
    crop_rows = "crop_rows"
    understory_crop = "understory_crop"
    clearing = "clearing"
    bare_soil = "bare_soil"
    burn_scar = "burn_scar"
    road = "road"
    regrowth = "regrowth"
    cloud = "cloud"
    other = "other"


class LandUse(str, Enum):
    agroforestry = "agroforestry"
    natural_forest = "natural_forest"
    open_cropland = "open_cropland"
    monoculture_plantation = "monoculture_plantation"
    unclear = "unclear"


Unit = Annotated[float, Field(ge=0.0, le=1.0)]


class Cue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str = Field(min_length=2, max_length=80)
    kind: CueKind
    year: int = Field(ge=2015, le=2030)
    box: tuple[Unit, Unit, Unit, Unit]  # x0, y0, x1, y1 as fractions of the chip

    @field_validator("box")
    @classmethod
    def _ordered(cls, b):
        x0, y0, x1, y1 = b
        if not (x1 > x0 and y1 > y0):
            raise ValueError("box must be x0<x1 and y0<y1")
        if (x1 - x0) * (y1 - y0) < 0.0004:
            raise ValueError("box too small to be a visual cue")
        return b


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Label
    confidence: Unit
    land_use_2020: LandUse
    ndvi_trend: str = Field(pattern=r"^(stable|declining|sharp_drop|increasing|unclear)$")
    change_date: str | None = Field(default=None, pattern=r"^\d{4}(-\d{2})?$")
    cues: list[Cue] = Field(default_factory=list, max_length=8)
    reasoning_summary: str = Field(min_length=20, max_length=700)
    evidence_needed: list[Annotated[str, Field(max_length=200)]] = Field(default_factory=list, max_length=5)

    @field_validator("reasoning_summary")
    @classmethod
    def _no_compliance_claims(cls, v: str) -> str:
        if BANNED.search(v):
            raise ValueError("verdict text must not claim compliance or certification")
        return v

    @model_validator(mode="after")
    def _dates_match_label(self):
        year = int(self.change_date[:4]) if self.change_date else None
        if self.verdict is Label.real_clearing:
            if year is None:
                raise ValueError("real_clearing needs a change_date")
            if year <= CUTOFF_YEAR:
                raise ValueError("clearing on or before 2020 is before the EUDR cut-off; not real_clearing")
        if self.verdict is Label.likely_false_positive and year is not None and year > CUTOFF_YEAR:
            raise ValueError("likely_false_positive cannot carry a post-2020 change_date")
        if self.verdict is not Label.insufficient_evidence and not self.cues:
            raise ValueError("a decisive verdict must point at least one visual cue")
        return self


def json_schema() -> dict:
    """Strict JSON schema for response_format (OpenAI-compatible structured output)."""
    return Verdict.model_json_schema()


def parse(text: str) -> Verdict:
    """Parse model text into a Verdict. Accepts a fenced ```json block too."""
    return Verdict.model_validate(json.loads(extract_json(text)))


def extract_json(raw: str) -> str:
    """Drop <think> blocks and fences, then return the first {...} span (scanning from the left) that parses."""
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S | re.I).strip()
    if re.search(r"<think>", text, re.I):
        text = text[text.find("{"):]
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    end = text.rfind("}")
    if end < 0:
        raise ValueError("no JSON object in model output")
    start = text.find("{")
    while 0 <= start < end:
        try:
            json.loads(text[start:end + 1])
            return text[start:end + 1]
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
    raise ValueError("no parseable JSON object in model output")


def try_parse(text: str) -> tuple[Verdict | None, str | None]:
    try:
        return parse(text), None
    except (ValueError, ValidationError) as e:  # json.JSONDecodeError is a ValueError
        return None, str(e).splitlines()[0][:300]


MIN_CONFIDENCE = 0.6
LOSS_GUARD_PCT = 20.0


def combine(samples: list[Verdict | None], *, loss_post2020_pct: float = 0.0) -> dict:
    """Self-consistency: every sample must parse and agree, or the plot is insufficient.

    Then deterministic guardrails keep real risks red:
      * agreed confidence below MIN_CONFIDENCE -> insufficient
      * a "false positive" call on a plot where the UMD loss layer shows >= LOSS_GUARD_PCT post-2020 loss
        -> insufficient (the model may not overrule a loss signal on its own; a human must)
    """
    rules: list[str] = []
    if not samples:
        return {"final": Label.insufficient_evidence.value, "confidence": 0.0, "rules": ["no samples"], "agreed": False}
    if any(s is None for s in samples):
        return {"final": Label.insufficient_evidence.value, "confidence": 0.0,
                "rules": ["a sample failed schema validation"], "agreed": False}
    labels = {s.verdict for s in samples}  # type: ignore[union-attr]
    if len(labels) > 1:
        return {"final": Label.insufficient_evidence.value, "confidence": 0.0,
                "rules": ["samples disagreed: " + " vs ".join(sorted(v.value for v in labels))], "agreed": False}
    label = labels.pop()
    conf = round(min(s.confidence for s in samples), 3)  # type: ignore[union-attr]
    final = label
    if label is not Label.insufficient_evidence and conf < MIN_CONFIDENCE:
        final = Label.insufficient_evidence
        rules.append(f"agreed confidence {conf:.2f} below {MIN_CONFIDENCE:.2f}")
    if label is Label.likely_false_positive and loss_post2020_pct >= LOSS_GUARD_PCT:
        final = Label.insufficient_evidence
        rules.append(f"loss layer shows {loss_post2020_pct:.0f}% post-2020 loss; model cannot clear it alone")
    if not rules:
        rules.append("two samples agreed")
    return {"final": final.value, "model_label": label.value, "confidence": conf, "rules": rules, "agreed": True}
