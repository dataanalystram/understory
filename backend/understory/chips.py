"""Sentinel-2 chips and NDVI. Offline from bundled AOI rasters; online via AWS Earth Search STAC."""
from __future__ import annotations

import io
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

YEARS = [2019, 2020, 2022, 2024, 2026]
CHIP = 96
STAC_URL = "https://earth-search.aws.element84.com/v1/search"
CLOUD_SCL = (3, 8, 9, 10)  # cloud shadow, cloud medium/high, cirrus


def ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    nir = nir.astype("float32")
    red = red.astype("float32")
    den = nir + red
    out = np.full(nir.shape, np.nan, dtype="float32")
    ok = den > 0
    out[ok] = (nir[ok] - red[ok]) / den[ok]
    return out


def decode_ndvi8(a: np.ndarray) -> np.ndarray:
    v = a.astype("float32") / 127.5 - 1.0
    v[a == 0] = np.nan
    return v


def ndvi_trend(series: list[dict]) -> dict:
    """Summarise NDVI around the cut-off. Uses only cloud-free observations."""
    pts = {s["year"]: s["ndvi_mean"] for s in series if s.get("ndvi_mean") is not None and s.get("cloud_frac", 0) < 0.3}
    base = [pts[y] for y in (2019, 2020) if y in pts]
    after = [pts[y] for y in sorted(pts) if y > 2020]
    if not base or not after:
        return {"label": "unclear", "baseline": None, "min_after": None, "drop": None}
    b = max(base)
    lo = min(after)
    drop = round(b - lo, 3)
    label = "sharp_drop" if drop >= 0.15 else "declining" if drop >= 0.07 else "increasing" if after[-1] - b > 0.05 else "stable"
    return {"label": label, "baseline": round(b, 3), "min_after": round(lo, 3), "drop": drop}


def colour_ndvi(v: np.ndarray) -> np.ndarray:
    stops = np.array([[0.0, 176, 141, 87], [0.35, 217, 207, 156], [0.6, 120, 160, 90], [0.85, 31, 91, 58]])
    x = np.clip(np.nan_to_num(v, nan=0.0), 0, 0.85)
    out = np.zeros(x.shape + (3,), dtype="uint8")
    for c in range(3):
        out[..., c] = np.interp(x, stops[:, 0], stops[:, c + 1]).astype("uint8")
    return out


def cloud_fraction(scl: np.ndarray, mask: np.ndarray | None = None) -> float:
    c = np.isin(scl, CLOUD_SCL) | (scl == 0)
    if mask is not None:
        c = c[mask]
    return float(c.mean()) if c.size else 1.0


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def polygon_mask(pts: list[tuple[float, float]], h: int, w: int) -> np.ndarray:
    img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(img).polygon([tuple(p) for p in pts], fill=1)
    return np.array(img, dtype=bool)


class AOI:
    """A bundled demo area: Hansen layers + one dry-season Sentinel-2 scene per year on a shared UTM grid."""

    def __init__(self, ship: dict, root: Path):
        self.id = ship["id"]
        self.dir = root / "aoi" / ship["id"]
        g = ship["grid"]
        self.epsg = g["epsg"]
        a, b, c, d, e, f = g["transform"]
        self.tr = (a, b, c, d, e, f)
        self.w, self.h = g["width"], g["height"]
        self.bbox = ship["bbox"]
        self.scenes = {s["year"]: s for s in ship["scenes"]}

    def corners(self) -> list[list[float]]:
        from pyproj import Transformer

        inv = Transformer.from_crs(self.epsg, 4326, always_xy=True)
        px, _, ox, _, py, oy = self.tr
        out = []
        for x, y in ((0, 0), (self.w, 0), (self.w, self.h), (0, self.h)):
            lon, lat = inv.transform(ox + x * px, oy + y * py)
            out.append([round(lon, 6), round(lat, 6)])
        return out

    def contains(self, lon: float, lat: float) -> bool:
        x0, y0, x1, y1 = self.bbox
        return x0 <= lon <= x1 and y0 <= lat <= y1

    @lru_cache(maxsize=1)
    def layers(self) -> tuple[np.ndarray, np.ndarray]:
        z = np.load(self.dir / "layers.npz")
        return z["treecover2000"], z["lossyear"]

    @lru_cache(maxsize=16)
    def band(self, year: int, kind: str) -> np.ndarray:
        return np.array(Image.open(self.dir / f"{year}_{kind}.png"))

    def to_px(self, lonlat: list[list[float]]) -> list[tuple[float, float]]:
        from pyproj import Transformer

        fwd = Transformer.from_crs(4326, self.epsg, always_xy=True)
        a, _, c, _, e, f = self.tr
        out = []
        for lon, lat in lonlat:
            x, y = fwd.transform(lon, lat)
            out.append(((x - c) / a, (y - f) / e))
        return out


@lru_cache(maxsize=4)
def load_demo(root: str) -> dict:
    return json.loads((Path(root) / "demo" / "shipments.json").read_text())


def aois(data_dir: Path) -> list[AOI]:
    d = load_demo(str(data_dir))
    return [AOI(s, data_dir / "demo") for s in d["shipments"]]


def build_plot_assets(plot: dict, aoi: AOI, out_dir: Path) -> dict:
    """For an uploaded plot inside a bundled AOI: layer stats, NDVI series and chips."""
    from .screen import layer_stats

    ring = plot["geometry"]["coordinates"][0]
    pts = aoi.to_px(ring[:-1] if ring[0] == ring[-1] else ring)
    mask = polygon_mask(pts, aoi.h, aoi.w)
    if not mask.any():
        raise ValueError("plot polygon is smaller than one 10 m pixel")
    tc, ly = aoi.layers()
    layers = layer_stats(tc, ly, mask)
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    half = CHIP // 2
    x0 = int(min(max(round(cx) - half, 0), aoi.w - CHIP))
    y0 = int(min(max(round(cy) - half, 0), aoi.h - CHIP))
    out_dir.mkdir(parents=True, exist_ok=True)
    series = []
    for y in YEARS:
        nd = decode_ndvi8(aoi.band(y, "ndvi8"))
        cl = aoi.band(y, "cloud") > 0
        vals = nd[mask]
        series.append({
            "year": y, "date": aoi.scenes[y]["date"], "scene": aoi.scenes[y]["scene"],
            "ndvi_mean": None if np.all(np.isnan(vals)) else round(float(np.nanmean(vals)), 3),
            "cloud_frac": round(float(cl[mask].mean()), 3),
        })
        rgb = aoi.band(y, "rgb")[y0:y0 + CHIP, x0:x0 + CHIP]
        Image.fromarray(rgb).save(out_dir / f"{y}_rgb.png")
        Image.fromarray(colour_ndvi(nd[y0:y0 + CHIP, x0:x0 + CHIP])).save(out_dir / f"{y}_ndvi.png")
    return {
        "layers": layers,
        "series": series,
        "chip": {"size_px": CHIP, "gsd_m": 10,
                 "polygon": [[round((x - x0) / CHIP, 4), round((y - y0) / CHIP, 4)] for x, y in pts]},
    }


def stac_search(lon: float, lat: float, start: str, end: str, max_cloud: int = 30, limit: int = 10) -> list[dict]:
    """Online path for plots outside the bundled AOIs (no auth needed)."""
    import httpx

    body = {"collections": ["sentinel-2-l2a"], "intersects": {"type": "Point", "coordinates": [lon, lat]},
            "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z", "query": {"eo:cloud_cover": {"lt": max_cloud}},
            "limit": limit}
    r = httpx.post(STAC_URL, json=body, timeout=30)
    r.raise_for_status()
    feats = r.json().get("features", [])
    return sorted(feats, key=lambda f: f["properties"].get("eo:cloud_cover", 100))


def chip_bbox_from_polygon(poly: list[list[float]], pad: float = 0.08) -> tuple[float, float, float, float]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return (max(min(xs) - pad, 0.0), max(min(ys) - pad, 0.0), min(max(xs) + pad, 1.0), min(max(ys) + pad, 1.0))


def haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))
