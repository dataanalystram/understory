"""Orchestration: seed demo data, ingest uploads, screen, second look, evidence, sign-off, eval."""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import math
import re
from pathlib import Path

from . import evidence as ev
from . import fixtures
from .agent import SecondLook
from .chips import aois, build_plot_assets, load_demo, ndvi_trend
from .config import Settings
from .db import DB
from .inference import get_client
from .ledger import Ledger
from .screen import area_ha, screen_plot

SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]{1,40}$")


class Service:
    def __init__(self, settings: Settings, db: DB | None = None):
        self.s = settings
        self.db = db or DB(settings.db_path)
        self.ledger = Ledger(self.db, settings)
        self.client = get_client(settings, fixtures.synthesise)
        self.agent = SecondLook(self.client, self.ledger, samples=settings.samples)
        self.runtime = Path(settings.db_path).parent / "runtime" if settings.db_path != ":memory:" else \
            settings.data_dir / "runtime"

    # ------------------------------------------------------------------ paths
    def chip_dir(self, plot_id: str) -> Path:
        if not SAFE_ID.match(plot_id):
            raise ValueError("bad plot id")
        demo = self.s.data_dir / "demo" / "chips" / plot_id
        return demo if demo.exists() else self.runtime / "chips" / plot_id

    # ------------------------------------------------------------------ seed
    def seed_demo(self, force: bool = False) -> int:
        if not force and self.db.q("SELECT 1 FROM shipments WHERE demo=1 LIMIT 1"):
            return 0
        data = load_demo(str(self.s.data_dir))
        recorded = self._recorded()
        n = 0
        for ship in data["shipments"]:
            meta = {k: v for k, v in ship.items() if k not in ("plots", "grid")}
            meta["demo"] = True
            meta["sources"] = data["sources"]
            self.db.put("shipments", "id", ship["id"], meta, demo=1)
            for p in ship["plots"]:
                self.db.put("plots", "id", p["id"], p, shipment_id=ship["id"])
                scr = screen_plot(p)
                self.db.put("screens", "plot_id", p["id"], scr)
                if scr["flagged"]:
                    if p["id"] in recorded:
                        self.db.put("verdicts", "plot_id", p["id"], recorded[p["id"]])
                    else:
                        self._second_look(p, meta)
                n += 1
        self._seed_evidence()
        return n

    def _recorded(self) -> dict:
        """Live Nemotron results saved by scripts/run_live_eval.py take precedence over fixtures."""
        d = self.s.data_dir / "recorded"
        out = {}
        if d.exists():
            for f in d.glob("*.json"):
                v = json.loads(f.read_text())
                out[v["plot_id"]] = v
        return out

    def _seed_evidence(self) -> None:
        man = self.s.data_dir / "demo" / "evidence" / "manifest.json"
        if not man.exists():
            return
        for item in json.loads(man.read_text()):
            path = man.parent / item["file"]
            self.add_evidence(item["plot_id"], item["file"], path.read_bytes(), kind=item["kind"], demo=True)

    # ------------------------------------------------------------------ reads
    def shipments(self) -> list[dict]:
        out = []
        for r in self.db.q("SELECT id, data, demo, created FROM shipments ORDER BY demo DESC, created DESC"):
            meta = json.loads(r["data"])
            plots = self.plots(r["id"])
            out.append(meta | {"id": r["id"], "created": r["created"], "counts": self._counts(plots),
                               "usage": self.ledger.summary([p["id"] for p in plots]) if plots else None})
        return out

    def _counts(self, plots: list[dict]) -> dict:
        c = {"plots": len(plots), "clear": 0, "flagged": 0, "likely_false_positive": 0, "real_clearing": 0,
             "insufficient_evidence": 0, "pending": 0, "signed_off": 0}
        for p in plots:
            s = p.get("screen") or {}
            if s.get("flagged"):
                c["flagged"] += 1
                v = p.get("verdict")
                c[v["final"] if v else "pending"] += 1
            else:
                c["clear"] += 1
            if p.get("signoff"):
                c["signed_off"] += 1
        return c

    def plots(self, shipment_id: str) -> list[dict]:
        rows = self.db.q("SELECT id, data FROM plots WHERE shipment_id=? ORDER BY id", (shipment_id,))
        return [self._enrich(json.loads(r["data"])) for r in rows]

    def _enrich(self, p: dict) -> dict:
        p = dict(p)
        p["screen"] = self.db.get("screens", "plot_id", p["id"])
        p["verdict"] = self.db.get("verdicts", "plot_id", p["id"])
        p["signoff"] = self.db.get("signoffs", "plot_id", p["id"])
        p["trend"] = ndvi_trend(p.get("series", []))
        return p

    def shipment(self, sid: str) -> dict | None:
        meta = self.db.get("shipments", "id", sid)
        if meta is None:
            return None
        plots = self.plots(sid)
        aoi_id = sid if meta.get("demo") else meta.get("aoi")
        return meta | {"id": sid, "plots": plots, "counts": self._counts(plots),
                       "usage": self.ledger.summary([p["id"] for p in plots]),
                       "imagery": self.aoi_corners(aoi_id) if aoi_id else None}

    def aoi_corners(self, aoi_id: str) -> dict | None:
        """Lon/lat corners (TL, TR, BR, BL) of the bundled Sentinel-2 mosaic, for a map image overlay."""
        a = next((x for x in aois(self.s.data_dir) if x.id == aoi_id), None)
        if a is None:
            return None
        return {"aoi": a.id, "corners": a.corners(), "years": sorted(a.scenes)}

    def plot(self, pid: str) -> dict | None:
        rows = self.db.q("SELECT data, shipment_id FROM plots WHERE id=?", (pid,))
        if not rows:
            return None
        p = self._enrich(json.loads(rows[0]["data"]))
        p["shipment_id"] = rows[0]["shipment_id"]
        p["evidence"] = self.db.evidence_for(pid)
        p["usage"] = self.ledger.rows([pid])
        return p

    # ------------------------------------------------------------------ actions
    def _second_look(self, plot: dict, shipment: dict) -> dict:
        v = self.agent.run(plot, shipment, self.chip_dir(plot["id"]))
        self.db.put("verdicts", "plot_id", plot["id"], v)
        return v

    def second_look(self, pid: str) -> dict:
        p = self.plot(pid)
        if p is None:
            raise KeyError(pid)
        if not (p.get("screen") or {}).get("flagged"):
            raise ValueError("only flagged plots get a second look")
        ship = self.db.get("shipments", "id", p["shipment_id"]) or {}
        return self._second_look(p, ship)

    def ingest(self, name: str, commodity: str, filename: str, raw: bytes, country: str = "", supplier: str = "") -> dict:
        feats = parse_plots(filename, raw)
        if not feats:
            raise ValueError("no plots found in the file")
        if len(feats) > self.s.max_upload_plots:
            raise ValueError(f"at most {self.s.max_upload_plots} plots per upload on the public demo")
        n = len(self.db.q("SELECT 1 FROM shipments")) + 1
        sid = f"up-{dt.datetime.now(dt.UTC):%Y%m%d%H%M%S}-{n}"
        areas = aois(self.s.data_dir)
        first = feats[0]["geometry"]
        lon, lat = _centroid(first)
        aoi = next((a for a in areas if a.contains(lon, lat)), None)
        demo_ship = next((s for s in load_demo(str(self.s.data_dir))["shipments"] if aoi and s["id"] == aoi.id), {})
        meta = {"name": name[:80] or "Uploaded shipment", "commodity": commodity if commodity in ("coffee", "cocoa") else "coffee",
                "country": country[:60] or demo_ship.get("country", ""), "region": demo_ship.get("region", ""),
                "supplier": supplier[:80] or demo_ship.get("supplier", ""), "language": demo_ship.get("language", "en"),
                "demo": False, "uploaded_file": filename[:120], "aoi": aoi.id if aoi else None,
                "scenes": demo_ship.get("scenes", []), "sources": load_demo(str(self.s.data_dir))["sources"]}
        self.db.put("shipments", "id", sid, meta, demo=0)
        for i, f in enumerate(feats, 1):
            pid = f"U{n}-{i:03d}"
            plot = {"id": pid, "ref": f.get("ref"), "geometry": f["geometry"], "area_ha": area_ha(f["geometry"])}
            lo, la = _centroid(f["geometry"])
            a = next((x for x in areas if x.contains(lo, la)), None)
            if a and f["geometry"]["type"] == "Polygon":
                plot |= build_plot_assets(plot, a, self.runtime / "chips" / pid)
            self.db.put("plots", "id", pid, plot, shipment_id=sid)
            self.db.put("screens", "plot_id", pid, screen_plot(plot))
        return {"id": sid, "plots": len(feats), "aoi": meta["aoi"]}

    def run_shipment(self, sid: str) -> dict:
        ship = self.shipment(sid)
        if ship is None:
            raise KeyError(sid)
        done = 0
        for p in ship["plots"]:
            if (p.get("screen") or {}).get("flagged") and not p.get("verdict"):
                self._second_look(p, ship)
                done += 1
        return {"id": sid, "second_looks": done}

    def add_evidence(self, pid: str, filename: str, raw: bytes, kind: str = "photo", demo: bool = False) -> dict:
        p = self.plot(pid)
        if p is None:
            raise KeyError(pid)
        ship = self.db.get("shipments", "id", p["shipment_id"]) or {}
        item: dict = {"kind": kind, "filename": filename[:120], "bytes": len(raw), "demo": demo}
        if kind == "photo":
            item["location"] = ev.check_photo_location(raw, p["geometry"])
            purpose = "read_photo"
        else:
            purpose = "read_document"
        ctx = {"purpose": purpose, "plot": p, "filename": filename, "language": ship.get("language", "en"),
               "commodity": ship.get("commodity")}
        if self.client.mode == "fixture":
            out = fixtures.synthesise(ctx)
            item["reading"] = out["content"]
            u = out["usage"]
            self.ledger.record(plot_id=pid, purpose=purpose, mode="fixture", prompt_tokens=u["prompt_tokens"],
                               completion_tokens=u["completion_tokens"], cached_tokens=u.get("cached_tokens", 0))
        else:
            item["reading"] = self._live_read(raw, purpose, p, ship)
        item["reading_mode"] = self.client.mode
        item["id"] = self.db.add_evidence(pid, item)
        return item

    def _live_read(self, raw: bytes, purpose: str, plot: dict, ship: dict) -> dict:
        import base64

        mime = "image/jpeg" if raw[:3] == b"\xff\xd8\xff" else "image/png"
        ask = ("Describe what this field photo shows about land use. JSON: scene, visible[], consistent_with "
               "(agroforestry|natural_forest|open_cropland|recent_clearing|unclear), confidence 0-1."
               if purpose == "read_photo" else
               "Read this document for an EUDR plot review. JSON: doc_type, language, plot_reference, holder, dates[], "
               "statements[] (translated to English), supports_verdict, caveats[]. Never judge compliance.")
        msgs = [{"role": "system", "content": "You read evidence for a deforestation due-diligence reviewer. JSON only."},
                {"role": "user", "content": [{"type": "text", "text": f"Plot {plot['id']}, {ship.get('commodity')}. {ask}"},
                                             {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(raw).decode()}}]}]
        self.ledger.check(4000, "live")
        res = self.client.chat(msgs, response_format={"type": "json_object"}, max_tokens=4096)
        self.ledger.record(plot_id=plot["id"], purpose=purpose, mode=res.mode, prompt_tokens=res.prompt_tokens,
                           completion_tokens=res.completion_tokens, cached_tokens=res.cached_tokens,
                           latency_ms=res.latency_ms, request_id=res.request_id)
        try:
            return json.loads(res.text[res.text.index("{"): res.text.rindex("}") + 1])
        except ValueError:
            return {"raw": res.text[:1000]}

    def request(self, pid: str, language: str | None = None) -> dict:
        p = self.plot(pid)
        if p is None:
            raise KeyError(pid)
        ship = self.db.get("shipments", "id", p["shipment_id"]) or {}
        final = (p.get("verdict") or {}).get("final", "insufficient_evidence")
        return ev.request_letter(p, ship, final, language)

    def signoff(self, pid: str, reviewer: str, decision: str, note: str = "") -> dict:
        if decision not in {"accept", "override_clear", "override_risk", "request_evidence"}:
            raise ValueError("unknown decision")
        if self.plot(pid) is None:
            raise KeyError(pid)
        rec = {"reviewer": reviewer.strip()[:80] or "anonymous", "decision": decision, "note": note[:1000],
               "at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
        self.db.put("signoffs", "plot_id", pid, rec)
        return rec

    # ------------------------------------------------------------------ eval
    def evaluate(self) -> dict:
        rows = []
        for r in self.db.q("SELECT p.id, p.data, s.data sdata FROM plots p JOIN shipments s ON s.id=p.shipment_id "
                           "WHERE s.demo=1 ORDER BY p.id"):
            p = self._enrich(json.loads(r["data"]))
            p["commodity"] = json.loads(r["sdata"]).get("commodity")
            rows.append(p)
        return evaluate_rows(rows, self.client.mode)


def evaluate_rows(rows: list[dict], mode: str) -> dict:
    flagged = [p for p in rows if (p.get("screen") or {}).get("flagged")]
    # a flagged plot with no post-2020 loss in the label layer is a false flag, whatever its forest share
    ff = [p for p in flagged if p.get("demo_truth") in ("false_flag", "clear")]
    real = [p for p in flagged if p.get("demo_truth") == "real"]
    fin = lambda p: (p.get("verdict") or {}).get("final", "pending")  # noqa: E731
    cleared = [p for p in ff if fin(p) == "likely_false_positive"]
    kept = [p for p in real if fin(p) in ("real_clearing", "insufficient_evidence")]
    named = [p for p in real if fin(p) == "real_clearing"]
    missed = [p for p in real if fin(p) == "likely_false_positive"]
    to_human = [p for p in flagged if fin(p) == "insufficient_evidence"]

    def baseline(p):  # NDVI-drop rule, no model
        d = (p.get("trend") or {}).get("drop")
        return "real_clearing" if d is not None and d >= 0.08 else "likely_false_positive"

    b_cleared = [p for p in ff if baseline(p) == "likely_false_positive"]
    b_kept = [p for p in real if baseline(p) == "real_clearing"]
    failures = []
    for p in flagged:
        f = fin(p)
        want = "real_clearing" if p.get("demo_truth") == "real" else "likely_false_positive"
        if f != want:
            v = p.get("verdict") or {}
            sev = "danger" if (p.get("demo_truth") == "real" and f == "likely_false_positive") else \
                "caught" if f == "insufficient_evidence" else "conservative"
            failures.append({"plot_id": p["id"], "truth": p.get("demo_truth"), "final": f,
                             "model_label": v.get("model_label"), "rules": v.get("rules", []), "severity": sev,
                             "reasoning": (v.get("primary") or {}).get("reasoning_summary"),
                             "commodity": p.get("commodity")})
    pct = lambda a, b: round(100 * len(a) / len(b), 1) if b else None  # noqa: E731
    return {
        "mode": mode,
        "label_source": "Demo labels from Hansen/UMD GFC-2024 loss year (2021-2024 loss = real clearing). Not field verified.",
        "plots": len(rows), "flagged": len(flagged), "false_flags": len(ff), "real_clearings": len(real),
        "false_flags_cleared": len(cleared), "clearance_rate_pct": pct(cleared, ff),
        "real_kept": len(kept), "recall_floor_pct": pct(kept, real),
        "real_named": len(named), "real_named_pct": pct(named, real),
        "real_missed": len(missed), "sent_to_human": len(to_human),
        "baseline": {"name": "NDVI drop >= 0.08 rule (no model)", "clearance_rate_pct": pct(b_cleared, ff),
                     "recall_pct": pct(b_kept, real)},
        "failures": failures,
    }


# ---------------------------------------------------------------------- parsing
def _centroid(g: dict) -> tuple[float, float]:
    if g["type"] == "Point":
        return float(g["coordinates"][0]), float(g["coordinates"][1])
    ring = g["coordinates"][0]
    pts = ring[:-1] if ring[0] == ring[-1] else ring
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def _square(lon: float, lat: float, ha: float) -> dict:
    side = math.sqrt(max(ha, 0.05) * 10_000)
    dlat = side / 2 / 111_320
    dlon = side / 2 / (111_320 * math.cos(math.radians(lat)))
    ring = [[lon - dlon, lat - dlat], [lon + dlon, lat - dlat], [lon + dlon, lat + dlat], [lon - dlon, lat + dlat],
            [lon - dlon, lat - dlat]]
    return {"type": "Polygon", "coordinates": [[[round(x, 7), round(y, 7)] for x, y in ring]]}


def _valid_lonlat(lon: float, lat: float) -> bool:
    return -180 <= lon <= 180 and -90 <= lat <= 90


def parse_plots(filename: str, raw: bytes) -> list[dict]:
    """GeoJSON FeatureCollection (Polygon/Point) or CSV with id,lat,lon[,area_ha]."""
    if len(raw) > 2_000_000:
        raise ValueError("file too large (2 MB max)")
    text = raw.decode("utf-8-sig", errors="strict")
    out = []
    if filename.lower().endswith((".geojson", ".json")) or text.lstrip().startswith("{"):
        gj = json.loads(text)
        feats = gj.get("features", []) if gj.get("type") == "FeatureCollection" else [gj]
        for i, f in enumerate(feats, 1):
            g = f.get("geometry") or {}
            props = f.get("properties") or {}
            if g.get("type") == "Polygon":
                ring = g["coordinates"][0]
                if len(ring) < 4 or not all(_valid_lonlat(*pt[:2]) for pt in ring):
                    raise ValueError(f"feature {i}: invalid polygon")
                if ring[0] != ring[-1]:
                    ring = ring + [ring[0]]
                out.append({"ref": str(props.get("id", i)), "geometry": {"type": "Polygon", "coordinates": [[pt[:2] for pt in ring]]}})
            elif g.get("type") == "Point":
                lon, lat = g["coordinates"][:2]
                if not _valid_lonlat(lon, lat):
                    raise ValueError(f"feature {i}: invalid point")
                out.append({"ref": str(props.get("id", i)), "geometry": _square(lon, lat, float(props.get("area_ha", 1.0)))})
            else:
                raise ValueError(f"feature {i}: only Polygon and Point are supported")
        return out
    reader = csv.DictReader(io.StringIO(text))
    for i, row in enumerate(reader, 1):
        r = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
        try:
            lat, lon = float(r["lat"]), float(r["lon"])
        except (KeyError, ValueError) as e:
            raise ValueError(f"row {i}: need numeric lat and lon columns") from e
        if not _valid_lonlat(lon, lat):
            raise ValueError(f"row {i}: coordinates out of range")
        out.append({"ref": r.get("id") or str(i), "geometry": _square(lon, lat, float(r.get("area_ha") or 1.0))})
    return out
