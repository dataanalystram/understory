"""Evidence dossier (HTML preview and WeasyPrint PDF) with a full audit trail."""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from . import __version__

TEMPLATES = Path(__file__).resolve().parent / "templates"
LABELS = {"likely_false_positive": "Likely false positive", "real_clearing": "Real clearing after 2020",
          "insufficient_evidence": "Insufficient evidence — human review", "pending": "Not yet reviewed"}
DECISIONS = {"accept": "Accepted the second look", "override_clear": "Overrode: no deforestation risk found",
             "override_risk": "Overrode: treat as risk", "request_evidence": "Requested more evidence"}


def _img(path: Path) -> str | None:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode() if path.exists() else None


def build_context(ship: dict, usage_rows: list[dict], chip_dir, settings) -> dict:
    plots = ship["plots"]
    flagged = [p for p in plots if (p.get("screen") or {}).get("flagged")]
    for p in flagged:
        d = chip_dir(p["id"])
        p["_chips"] = {"before": _img(d / "2020_rgb.png"), "after": _img(d / "2026_rgb.png"),
                       "ndvi_before": _img(d / "2020_ndvi.png"), "ndvi_after": _img(d / "2026_ndvi.png")}
        v = p.get("verdict") or {}
        p["_label"] = LABELS.get(v.get("final", "pending"))
        p["_final"] = v.get("final", "pending")
    totals = {"prompt": sum(r["prompt_tokens"] for r in usage_rows),
              "completion": sum(r["completion_tokens"] for r in usage_rows),
              "cost": round(sum(r["cost_usd"] for r in usage_rows), 5),
              "modes": sorted({r["mode"] for r in usage_rows})}
    body = json.dumps({"ship": ship["id"], "plots": [(p["id"], (p.get("verdict") or {}).get("inputs_sha256")) for p in plots]},
                      sort_keys=True)
    return {
        "ship": ship, "plots": plots, "flagged": flagged, "usage": usage_rows, "totals": totals,
        "labels": LABELS, "decisions": DECISIONS, "settings": settings, "version": __version__,
        "generated": dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "digest": hashlib.sha256(body.encode()).hexdigest(),
        "fixture": "fixture" in totals["modes"] or settings.mode != "live",
    }


def render_html(ctx: dict) -> str:
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html"]))
    return env.get_template("dossier.html").render(**ctx)


def render_pdf(html: str) -> bytes:
    from weasyprint import HTML

    return HTML(string=html, base_url=str(TEMPLATES)).write_pdf()
