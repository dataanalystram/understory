"""The second look: Nemotron 3.5 Super VL reads multi-year Sentinel-2 chips for one flagged plot."""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
from pathlib import Path

from .chips import YEARS, ndvi_trend
from .inference import ChatResult, InferenceError
from .ledger import CapExceeded, Ledger
from .verdict import combine, json_schema, try_parse

SYSTEM_PROMPT = """You are Understory, a remote-sensing analyst doing a second look at a farm plot that a
deforestation screen flagged under the EU Deforestation Regulation (EUDR). The EUDR cut-off date is
31 December 2020: land that was forest on that date and was converted to agriculture afterwards is a
real risk; tree crops grown under shade (agroforestry) that looked like forest on global maps, with no
conversion after 2020, are a common false positive.

You receive dry-season Sentinel-2 true-colour chips (10 m pixels, 960 m square, plot outline described
in fractional chip coordinates) for several years, NDVI chips for the cut-off year and the latest year,
the plot's NDVI series and the deterministic layer statistics.

Rules:
- Decide only one of: likely_false_positive, real_clearing, insufficient_evidence.
- real_clearing needs a change_date after 2020. likely_false_positive must not carry a post-2020 date.
- Point at what you see: every decisive verdict needs cue boxes [x0,y0,x1,y1] as fractions of the
  chip (0..1, origin top-left) and the year of the chip the cue is in.
- 10 m imagery cannot see under canopy. When the chips and the numbers disagree, or clouds hide the
  key years, answer insufficient_evidence and list what evidence would settle it.
- Never state or imply that a plot or shipment is compliant, certified or deforestation-free. A human
  makes that call.
- Reply with one JSON object that matches the schema. No prose outside it."""

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_chip",
        "description": "Fetch another chip for this plot: a year from the available list, as true colour or NDVI.",
        "parameters": {
            "type": "object",
            "properties": {
                "year": {"type": "integer", "enum": YEARS},
                "layer": {"type": "string", "enum": ["rgb", "ndvi"]},
            },
            "required": ["year", "layer"],
        },
    },
}]

EST_TOKENS = 9000  # per sample, for the cap pre-check


def _data_url(p: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()


def plot_brief(plot: dict, shipment: dict) -> str:
    L = plot.get("layers") or {}
    t = ndvi_trend(plot.get("series", []))
    poly = plot.get("chip", {}).get("polygon", [])
    lines = [
        f"Plot {plot['id']} — {shipment.get('commodity')} — {shipment.get('region')}, {shipment.get('country')}.",
        f"Area {plot.get('area_ha')} ha. Plot outline in chip fractions: {json.dumps(poly)}",
        f"Screen: {L.get('forest2020_pct')}% forest in the 2020 baseline; post-2020 loss {L.get('loss_post2020_pct')}% "
        f"(years {[y for y in L.get('loss_years', []) if y > 2020]}); pre-2021 loss {L.get('loss_pre2021_pct')}%.",
        "NDVI (plot mean, dry season): " + "; ".join(
            f"{s['year']} ({s['date']}): {s['ndvi_mean']} cloud {int(100 * s['cloud_frac'])}%" for s in plot.get("series", [])),
        f"Trend summary: {t}",
    ]
    return "\n".join(lines)


def build_messages(plot: dict, shipment: dict, chip_dir: Path, years: list[int] | None = None) -> list[dict]:
    years = years or YEARS
    content: list[dict] = [{"type": "text", "text": plot_brief(plot, shipment)}]
    for y in years:
        p = chip_dir / f"{y}_rgb.png"
        if p.exists():
            content.append({"type": "text", "text": f"True colour, {y} dry season:"})
            content.append({"type": "image_url", "image_url": {"url": _data_url(p)}})
    for y in (2020, years[-1]):
        p = chip_dir / f"{y}_ndvi.png"
        if p.exists():
            content.append({"type": "text", "text": f"NDVI, {y} (brown = bare, dark green = dense canopy):"})
            content.append({"type": "image_url", "image_url": {"url": _data_url(p)}})
    content.append({"type": "text", "text": "Return the verdict JSON."})
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]


def inputs_digest(messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()


class SecondLook:
    def __init__(self, client, ledger: Ledger, samples: int = 2):
        self.client = client
        self.ledger = ledger
        self.samples = samples

    def _call(self, messages, plot, shipment, sample: int, chip_dir: Path) -> ChatResult:
        mode = self.client.mode
        self.ledger.check(EST_TOKENS, mode)
        res = self.client.chat(
            messages,
            response_format={"type": "json_schema", "json_schema": {"name": "verdict", "schema": json_schema()}},
            tools=TOOLS if mode == "live" else None,
            temperature=0.6,
            seed=1000 + sample,
            fixture={"purpose": "second_look", "plot": plot, "sample": sample, "commodity": shipment.get("commodity")},
        )
        self.ledger.record(plot_id=plot["id"], purpose="second_look", mode=res.mode, prompt_tokens=res.prompt_tokens,
                           completion_tokens=res.completion_tokens, cached_tokens=res.cached_tokens,
                           latency_ms=res.latency_ms, request_id=res.request_id)
        rounds = 0
        while res.tool_calls and rounds < 2:  # the model may ask for more chips (live only)
            rounds += 1
            msgs = list(messages) + [{"role": "assistant", "content": res.text or "", "tool_calls": res.tool_calls}]
            extra: list[dict] = []
            for tc in res.tool_calls:
                try:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                    p = chip_dir / f"{int(args['year'])}_{'ndvi' if args.get('layer') == 'ndvi' else 'rgb'}.png"
                    ok = p.exists()
                except (KeyError, ValueError, TypeError):
                    ok, p, args = False, None, {}
                msgs.append({"role": "tool", "tool_call_id": tc.get("id"),
                             "content": json.dumps({"ok": ok, "note": "image follows in next user turn" if ok else "not available"})})
                if ok and p is not None:
                    extra += [{"type": "text", "text": f"{args.get('layer', 'rgb')} {args['year']}:"},
                              {"type": "image_url", "image_url": {"url": _data_url(p)}}]
            if extra:
                msgs.append({"role": "user", "content": extra})
            self.ledger.check(EST_TOKENS, mode)
            res = self.client.chat(msgs, response_format={"type": "json_schema", "json_schema": {"name": "verdict", "schema": json_schema()}},
                                   temperature=0.6, seed=1000 + sample)
            self.ledger.record(plot_id=plot["id"], purpose="second_look_tool", mode=res.mode, prompt_tokens=res.prompt_tokens,
                               completion_tokens=res.completion_tokens, cached_tokens=res.cached_tokens,
                               latency_ms=res.latency_ms, request_id=res.request_id)
        return res

    def run(self, plot: dict, shipment: dict, chip_dir: Path) -> dict:
        messages = build_messages(plot, shipment, chip_dir)
        digest = inputs_digest(messages)
        samples, parsed = [], []
        error = None
        for i in range(self.samples):
            try:
                res = self._call(messages, plot, shipment, i, chip_dir)
            except CapExceeded as e:
                error = str(e)
                break
            except InferenceError as e:
                error = str(e)
                parsed.append(None)
                samples.append({"sample": i, "error": error})
                continue
            v, err = try_parse(res.text)
            parsed.append(v)
            samples.append({
                "sample": i, "mode": res.mode, "request_id": res.request_id,
                "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
                "cached_tokens": res.cached_tokens, "latency_ms": res.latency_ms,
                "verdict": v.model_dump(mode="json") if v else None, "error": err,
            })
        layers = plot.get("layers") or {}
        if error and not samples:
            out = {"final": "insufficient_evidence", "confidence": 0.0, "rules": [error], "agreed": False}
        else:
            out = combine(parsed, loss_post2020_pct=float(layers.get("loss_post2020_pct", 0.0)))
            if error:
                out["rules"].append(error)
        primary = next((s["verdict"] for s in samples if s.get("verdict")), None)
        return {
            "plot_id": plot["id"], **out, "primary": primary, "samples": samples,
            "model": self.ledger.s.model, "provider": self.ledger.s.provider, "mode": self.client.mode,
            "inputs_sha256": digest, "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        }
