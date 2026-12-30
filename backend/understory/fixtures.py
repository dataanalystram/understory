"""Recorded-fixture responses for running without a Token Factory key.

These are authored by the Understory team, not produced by Nemotron. They follow the exact
verdict schema and use the plot's real numbers (NDVI series, UMD loss layer, chip polygon) so
that the pipeline, UI and tests exercise realistic shapes. Two demo plots carry deliberate
errors so the self-consistency rule, the loss guardrail and the failure gallery have work to do.
Token counts are estimates until a live run replaces them.
"""
from __future__ import annotations

import hashlib

from .chips import chip_bbox_from_polygon, ndvi_trend

# Deliberate failure cases (see eval page / failure gallery)
FORCED = {
    # false flag the model gets wrong: a 2022 NDVI dip (likely pruning or stumping) read as clearing
    "HN-003": ("real_clearing", "2022", 0.68, 0.71),
    # real clearing the model calls a false positive; the loss guardrail must catch it
    "HN-019": ("likely_false_positive", None, 0.72, 0.70),
}


def _h(*parts) -> float:
    d = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(d[:4], "big") / 2**32


def _box(b, dx=0.0, dy=0.0, grow=0.0):
    x0, y0, x1, y1 = b
    x0, y0, x1, y1 = x0 + dx - grow, y0 + dy - grow, x1 + dx + grow, y1 + dy + grow
    c = lambda v: round(min(max(v, 0.0), 1.0), 3)  # noqa: E731
    return [c(x0), c(y0), c(x1), c(y1)]


def _usage(pid: str, sample: int, purpose: str) -> dict:
    base = {"second_look": 5400, "read_document": 2600, "read_photo": 2300, "request_letter": 900}[purpose]
    p = base + int(_h(pid, sample, purpose, "p") * 500)
    c = (600 if purpose != "second_look" else 900) + int(_h(pid, sample, purpose, "c") * 700)
    cached = int(p * 0.8) if sample > 0 else 0
    return {"prompt_tokens": p, "completion_tokens": c, "cached_tokens": cached,
            "latency_ms": 2500 + int(_h(pid, sample, "l") * 6000), "estimated": True}


def _crop_word(commodity: str) -> str:
    return "coffee" if commodity == "coffee" else "cocoa"


def second_look(plot: dict, sample: int, commodity: str) -> dict:
    pid = plot["id"]
    layers = plot.get("layers") or {}
    loss = layers.get("loss_post2020_pct", 0.0)
    t = ndvi_trend(plot.get("series", []))
    drop = t["drop"] if t["drop"] is not None else 0.0
    poly = plot.get("chip", {}).get("polygon") or [[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]]
    b = chip_bbox_from_polygon(poly, pad=0.02)
    crop = _crop_word(commodity)
    post_years = [y for y in layers.get("loss_years", []) if y > 2020]
    jitter = (_h(pid, sample) - 0.5) * 0.06

    if pid in FORCED:
        label, cdate, c1, c2 = FORCED[pid]
        conf = c1 if sample == 0 else c2
    elif loss >= 25 and drop >= 0.08:
        label, cdate, conf = "real_clearing", str(post_years[0] if post_years else 2023), 0.86 + jitter
    elif loss == 0 and drop < 0.07:
        label, cdate, conf = "likely_false_positive", None, 0.82 + jitter
    else:
        # borderline: the two samples split, so self-consistency sends it to a human
        if sample == 0:
            label, cdate, conf = ("real_clearing", str(post_years[0] if post_years else 2023), 0.63) if loss > 0 else \
                ("likely_false_positive", None, 0.64)
        else:
            label, cdate, conf = "insufficient_evidence", None, 0.55

    base, after = t["baseline"], t["min_after"]
    if label == "real_clearing":
        yr = int(cdate[:4])
        before_year = 2020
        cues = [
            {"label": "Closed canopy before the cut-off", "kind": "shade_canopy", "year": before_year, "box": _box(b)},
            {"label": f"Canopy gone, bare soil by {yr if yr > 2022 else 2024}", "kind": "clearing",
             "year": 2024 if yr <= 2024 else 2026, "box": _box(b, grow=-0.02)},
        ]
        if pid not in FORCED:
            cues.append({"label": "Clearing edge cuts straight across crowns", "kind": "bare_soil", "year": 2026,
                         "box": _box(b, dx=0.03, dy=-0.02, grow=-0.05)})
        reason = (f"NDVI fell from {base:.2f} (2019-20 dry season) to {after:.2f} after 2020 and the UMD layer marks "
                  f"{loss:.0f}% of the plot as lost in {', '.join(map(str, post_years)) or cdate}. The later chips show a "
                  f"hard-edged opening where continuous crowns stood in 2020, not the even thinning of shade management.")
        if pid in FORCED:
            reason = (f"NDVI dipped from {base:.2f} to {after:.2f} in the 2022 dry season and the canopy texture in that "
                      f"chip looks broken. Read as partial clearing in 2022, though crowns return by 2024.")
        need = ["Dated field photos of the plot from 2021-2023", "Cooperative record of any renovation or pruning"]
        land = "agroforestry" if commodity == "coffee" else "natural_forest"
        trend = "sharp_drop" if drop >= 0.15 else "declining"
    elif label == "likely_false_positive":
        cues = [
            {"label": f"Spaced shade crowns over {crop} rows", "kind": "shade_canopy", "year": 2019, "box": _box(b)},
            {"label": "Same canopy pattern, no new gap", "kind": "shade_canopy", "year": 2026, "box": _box(b, grow=-0.01)},
            {"label": f"Lighter {crop} layer between crowns", "kind": "understory_crop", "year": 2020,
             "box": _box(b, dx=0.02, dy=0.02, grow=-0.06)},
        ]
        if pid in FORCED:
            reason = (f"NDVI stays near {base:.2f} and the crowns look evenly spaced, consistent with shade {crop}. "
                      f"No obvious opening is visible at 10 m.")
        else:
            reason = (f"NDVI held at {base:.2f} before the cut-off and never fell below {after:.2f} after it. The 2019 "
                      f"chip already shows evenly spaced crowns over a lighter, finer-textured layer typical of shade-grown "
                      f"{crop}; the same pattern persists in 2026. The baseline map counts this canopy as forest, but "
                      f"nothing indicates conversion after 2020.")
        need = ["One geotagged photo under the canopy"]
        land = "agroforestry"
        trend = "stable" if abs(drop) < 0.05 else "declining"
    else:
        cues = [{"label": "Canopy change unclear at 10 m", "kind": "other", "year": 2024, "box": _box(b)}]
        reason = (f"Signals conflict: NDVI moved from {base if base is not None else float('nan'):.2f} to "
                  f"{after if after is not None else float('nan'):.2f} and the loss layer shows {loss:.0f}% post-2020 loss, "
                  f"but the chips do not show a clear opening. Needs ground evidence.")
        need = ["Geotagged photos from inside the plot boundary", "Land-use history from the cooperative",
                "Higher-resolution imagery for 2021-2024"]
        land = "unclear"
        trend = "unclear"

    content = {
        "verdict": label, "confidence": round(min(max(conf, 0.0), 1.0), 2), "land_use_2020": land,
        "ndvi_trend": trend, "change_date": cdate, "cues": cues, "reasoning_summary": reason,
        "evidence_needed": need,
    }
    return {"content": content, "usage": _usage(pid, sample, "second_look"),
            "request_id": f"fixture-{pid}-{sample}"}


def read_document(ctx: dict) -> dict:
    plot = ctx["plot"]
    name = (ctx.get("filename") or "").lower()
    lang = ctx.get("language", "es")
    content = {
        "doc_type": "cooperative_land_use_declaration" if "decl" in name else "land_title" if "title" in name else "other",
        "language": lang,
        "plot_reference": plot["id"],
        "holder": "Demo producer (fictional)",
        "dates": ["2018-03-14"] if "decl" in name else [],
        "statements": [
            "Plot planted with shade-grown " + ("coffee" if lang == "es" else "cocoa") + " since 2012",
            "No forest clearing since 2015",
        ],
        "supports_verdict": "likely_false_positive",
        "caveats": ["Self-declaration; not independent verification"],
    }
    return {"content": content, "usage": _usage(plot["id"], 0, "read_document"), "request_id": f"fixture-doc-{plot['id']}"}


def read_photo(ctx: dict) -> dict:
    plot = ctx["plot"]
    crop = "coffee" if ctx.get("commodity") == "coffee" else "cocoa"
    content = {
        "scene": f"Shade-grown {crop} under mixed tree canopy",
        "visible": [f"{crop} shrubs", "tall shade trees", "leaf litter", "no stumps or burn marks"],
        "consistent_with": "agroforestry",
        "confidence": 0.74,
    }
    return {"content": content, "usage": _usage(plot["id"], 0, "read_photo"), "request_id": f"fixture-photo-{plot['id']}"}


def synthesise(ctx: dict) -> dict:
    purpose = ctx.get("purpose", "second_look")
    if purpose == "second_look":
        return second_look(ctx["plot"], ctx.get("sample", 0), ctx.get("commodity", "coffee"))
    if purpose == "read_document":
        return read_document(ctx)
    if purpose == "read_photo":
        return read_photo(ctx)
    raise ValueError(f"no fixture for purpose {purpose}")
