"""Build the two bundled demo shipments from open data.

Sources (all free, no account):
  * Sentinel-2 L2A COGs via the AWS Earth Search STAC API (Copernicus Sentinel data,
    processed by ESA; distributed by Element 84 / AWS Open Data).
  * Hansen/UMD/Google/USGS/NASA Global Forest Change 2024 v1.12 (treecover2000, lossyear).
    Used as the forest-2020 proxy because the JRC GFC2020 download service answered
    "temporary unavailability" when this was built (30 Dec 2026).

Run once: python scripts/build_demo_data.py  (needs rasterio, pyproj, numpy, pillow)
Output: backend/data/demo/{shipments.json, chips/<plot_id>/<year>_{rgb,ndvi}.png}

Plot polygons are synthetic smallholder outlines placed on real pixels; labels come
from UMD loss years and are NOT field verified. Everything is marked demo.
"""
from __future__ import annotations

import json
import math
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "backend" / "data" / "demo"
STAC = "https://earth-search.aws.element84.com/v1/search"
HANSEN = "https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12/Hansen_GFC-2024-v1.12_{layer}_{tile}.tif"
YEARS = [2019, 2020, 2022, 2024, 2026]
CHIP = 96  # px at 10 m = 960 m square
PLOT = 15  # px side of the base square = 150 m (~2.25 ha)

SHIPMENTS = [
    {
        "id": "hn-coffee-2027-01",
        "name": "Green coffee, Comayagua lot 14",
        "commodity": "coffee",
        "hs_code": "0901 11",
        "country": "Honduras",
        "region": "San José de Comayagua, Comayagua",
        "supplier": "Cooperativa demo Montecillos (fictional)",
        "language": "es",
        "bbox": (-88.09, 14.71, -88.04, 14.76),
        "hansen_tile": "20N_090W",
        "season": lambda y: (f"{y}-01-01", f"{y}-04-30"),
        "counts": {"clear": 4, "false_flag": 10, "real": 6},
    },
    {
        "id": "ci-cocoa-2027-01",
        "name": "Cocoa beans, Nawa consolidation 3",
        "commodity": "cocoa",
        "hs_code": "1801 00",
        "country": "Côte d'Ivoire",
        "region": "Nawa, Bas-Sassandra",
        "supplier": "Société coopérative demo de Nawa (fictional)",
        "language": "fr",
        "bbox": (-6.45, 5.95, -6.40, 6.00),
        "hansen_tile": "10N_010W",
        "season": lambda y: (f"{y - 1}-12-01", f"{y}-03-15"),
        "counts": {"clear": 4, "false_flag": 10, "real": 6},
    },
]


def utm_epsg(lon: float, lat: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def grid_for(bbox):
    lon0, lat0, lon1, lat1 = bbox
    epsg = utm_epsg((lon0 + lon1) / 2, (lat0 + lat1) / 2)
    fwd = Transformer.from_crs(4326, epsg, always_xy=True)
    xs, ys = fwd.transform([lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1])
    minx, maxx = math.floor(min(xs) / 10) * 10, math.ceil(max(xs) / 10) * 10
    miny, maxy = math.floor(min(ys) / 10) * 10, math.ceil(max(ys) / 10) * 10
    w, h = int((maxx - minx) / 10), int((maxy - miny) / 10)
    return epsg, from_origin(minx, maxy, 10, 10), w, h


def warp_read(url, epsg, transform, w, h, bands=None, resampling=Resampling.nearest):
    with rasterio.open(url) as src, WarpedVRT(
        src, crs=f"EPSG:{epsg}", transform=transform, width=w, height=h, resampling=resampling
    ) as vrt:
        return vrt.read(bands) if bands else vrt.read()


def pick_item(bbox, start, end):
    lon0, lat0, lon1, lat1 = bbox
    poly = {"type": "Polygon", "coordinates": [[[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]]}
    body = {
        "collections": ["sentinel-2-l2a"],
        "intersects": poly,
        "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
        "query": {"eo:cloud_cover": {"lt": 40}},
        "limit": 50,
    }
    feats = requests.post(STAC, json=body, timeout=60).json()["features"]
    # keep items whose footprint contains the whole AOI
    def contains(f):
        b = f["bbox"]
        return b[0] <= lon0 and b[1] <= lat0 and b[2] >= lon1 and b[3] >= lat1
    feats = [f for f in feats if contains(f)] or feats
    feats.sort(key=lambda f: f["properties"]["eo:cloud_cover"])
    return feats[:4]


def read_date(ship, year, grid):
    epsg, tr, w, h = grid
    start, end = ship["season"](year)
    best = None
    for item in pick_item(ship["bbox"], start, end):
        a = item["assets"]
        scl = warp_read(a["scl"]["href"], epsg, tr, w, h, 1)
        valid = scl > 0
        cloud = np.isin(scl, [3, 8, 9, 10]) | ~valid
        frac = float(cloud.mean())
        if best is None or frac < best[0]:
            best = (frac, item, scl)
        if frac < 0.03:
            break
    frac, item, scl = best
    a = item["assets"]
    rgb = warp_read(a["visual"]["href"], epsg, tr, w, h, [1, 2, 3])
    red = warp_read(a["red"]["href"], epsg, tr, w, h, 1).astype("float32")
    nir = warp_read(a["nir"]["href"], epsg, tr, w, h, 1).astype("float32")
    ndvi = np.where((nir + red) > 0, (nir - red) / (nir + red + 1e-6), np.nan)
    print(f"  {ship['id']} {year}: {item['id']} aoi-cloud={frac:.3f}")
    return {
        "year": year,
        "item": item["id"],
        "date": item["properties"]["datetime"][:10],
        "rgb": rgb,
        "ndvi": ndvi,
        "cloud": np.isin(scl, [3, 8, 9, 10]) | (scl == 0),
    }


def ndvi_png(ndvi):
    # paper-friendly ramp: bare (#b08d57) -> sparse (#d9cf9c) -> dense (#1f5b3a)
    stops = np.array([[0.0, 176, 141, 87], [0.35, 217, 207, 156], [0.6, 120, 160, 90], [0.85, 31, 91, 58]])
    v = np.clip(np.nan_to_num(ndvi, nan=0.0), 0, 0.85)
    out = np.zeros(v.shape + (3,), dtype="uint8")
    for c in range(3):
        out[..., c] = np.interp(v, stops[:, 0], stops[:, c + 1]).astype("uint8")
    return out


def stretch(rgb):
    x = rgb.transpose(1, 2, 0).astype("float32")
    lo, hi = np.percentile(x, 2), np.percentile(x, 98)
    return (np.clip((x - lo) / max(hi - lo, 1), 0, 1) ** 0.9 * 255).astype("uint8")


def polygon_px(cx, cy, rng, side=PLOT):
    """Irregular quadrilateral-ish smallholder outline around (cx, cy) in pixel space."""
    s = side / 2
    sx = s * rng.uniform(0.8, 1.3)
    sy = s * rng.uniform(0.7, 1.2)
    rot = rng.uniform(-0.5, 0.5)
    pts = []
    for ang in (225, 315, 45, 100, 135):
        a = math.radians(ang)
        r = 1 + rng.uniform(-0.18, 0.18)
        x, y = math.cos(a) * sx * 1.41 * r, math.sin(a) * sy * 1.41 * r
        x, y = x * math.cos(rot) - y * math.sin(rot), x * math.sin(rot) + y * math.cos(rot)
        pts.append((cx + x, cy + y))
    return pts


def poly_mask(pts, h, w):
    from PIL import ImageDraw

    img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(img).polygon(pts, fill=1)
    return np.array(img, dtype=bool)


def build(ship, rng):
    print(ship["id"])
    grid = grid_for(ship["bbox"])
    epsg, tr, w, h = grid
    tc = warp_read(HANSEN.format(layer="treecover2000", tile=ship["hansen_tile"]), epsg, tr, w, h, 1)
    ly = warp_read(HANSEN.format(layer="lossyear", tile=ship["hansen_tile"]), epsg, tr, w, h, 1)
    with ThreadPoolExecutor(5) as ex:
        dates = list(ex.map(lambda y: read_date(ship, y, grid), YEARS))
    by_year = {d["year"]: d for d in dates}
    forest2020 = (tc >= 30) & ((ly == 0) | (ly > 20))
    post = ly > 20
    pre = (ly > 0) & (ly <= 20)

    half = CHIP // 2
    cands = []
    for cy in range(half + 2, h - half - 2, 9):
        for cx in range(half + 2, w - half - 2, 9):
            sl = (slice(cy - 7, cy + 8), slice(cx - 7, cx + 8))
            n20 = np.nanmean(by_year[2020]["ndvi"][sl])
            n26 = np.nanmean(by_year[2026]["ndvi"][sl])
            n19 = np.nanmean(by_year[2019]["ndvi"][sl])
            cl = max(float(by_year[y]["cloud"][sl].mean()) for y in YEARS)
            cands.append(
                dict(cx=cx, cy=cy, f=float(forest2020[sl].mean()), post=float(post[sl].mean()),
                     pre=float(pre[sl].mean()), n19=n19, n20=n20, n26=n26, cl=cl)
            )
    taken: list[tuple[int, int]] = []

    def free(c):
        return all(abs(c["cx"] - x) > 24 or abs(c["cy"] - y) > 24 for x, y in taken)

    picks = []
    real = sorted(
        [c for c in cands if c["post"] >= 0.25 and c["f"] >= 0.3 and c["cl"] < 0.2 and (c["n20"] - c["n26"]) > 0.08],
        key=lambda c: -(c["post"] + (c["n20"] - c["n26"])),
    )
    ff = [c for c in cands if c["f"] >= 0.7 and c["post"] == 0 and c["pre"] < 0.05 and c["cl"] < 0.15
          and abs(c["n20"] - c["n26"]) < 0.06 and 0.55 < c["n20"] < 0.9]
    rng.shuffle(ff)
    clear = [c for c in cands if c["f"] < 0.08 and c["post"] == 0 and c["cl"] < 0.2]
    rng.shuffle(clear)
    for label, pool in (("real", real), ("false_flag", ff), ("clear", clear)):
        n = 0
        for c in pool:
            if n >= ship["counts"][label]:
                break
            if free(c):
                taken.append((c["cx"], c["cy"]))
                picks.append((label, c))
                n += 1
        print(f"  picked {n}/{ship['counts'][label]} {label} from {len(pool)}")

    # AOI rasters so uploaded plots inside the demo areas run the full pipeline offline
    adir = OUT / "aoi" / ship["id"]
    adir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(adir / "layers.npz", treecover2000=tc, lossyear=ly)
    for d in dates:
        Image.fromarray(stretch(d["rgb"])).save(adir / f"{d['year']}_rgb.png", optimize=True)
        nd8 = np.clip((np.nan_to_num(d["ndvi"], nan=-1) + 1) * 127.5, 0, 255).astype("uint8")
        Image.fromarray(nd8).save(adir / f"{d['year']}_ndvi8.png", optimize=True)
        Image.fromarray((d["cloud"] * 255).astype("uint8")).save(adir / f"{d['year']}_cloud.png", optimize=True)
    grid_meta = {"epsg": epsg, "transform": list(tr)[:6], "width": w, "height": h}

    inv = Transformer.from_crs(epsg, 4326, always_xy=True)
    plots = []
    rng.shuffle(picks)
    prefix = ship["id"].split("-")[0].upper()
    for i, (label, c) in enumerate(picks, 1):
        pid = f"{prefix}-{i:03d}"
        pts = polygon_px(c["cx"], c["cy"], rng)
        mask = poly_mask(pts, h, w)
        lonlat = []
        for x, y in pts + [pts[0]]:
            X, Y = tr * (x, y)
            lo, la = inv.transform(X, Y)
            lonlat.append([round(lo, 6), round(la, 6)])
        area_ha = float(mask.sum()) * 100 / 10_000
        series = []
        cdir = OUT / "chips" / pid
        cdir.mkdir(parents=True, exist_ok=True)
        x0, y0 = c["cx"] - half, c["cy"] - half
        for y in YEARS:
            d = by_year[y]
            nd = d["ndvi"][mask]
            cl = float(d["cloud"][mask].mean())
            series.append({
                "year": y, "date": d["date"], "scene": d["item"],
                "ndvi_mean": None if np.all(np.isnan(nd)) else round(float(np.nanmean(nd)), 3),
                "cloud_frac": round(cl, 3),
            })
            rgb = stretch(d["rgb"][:, y0:y0 + CHIP, x0:x0 + CHIP])
            Image.fromarray(rgb).save(cdir / f"{y}_rgb.png", optimize=True)
            Image.fromarray(ndvi_png(d["ndvi"][y0:y0 + CHIP, x0:x0 + CHIP])).save(cdir / f"{y}_ndvi.png", optimize=True)
        m = mask
        loss_years = sorted({int(v) + 2000 for v in np.unique(ly[m]) if v > 0})
        plots.append({
            "id": pid,
            "demo_truth": label,
            "area_ha": round(area_ha, 2),
            "geometry": {"type": "Polygon", "coordinates": [lonlat]},
            "chip": {
                "size_px": CHIP, "gsd_m": 10,
                "polygon": [[round((x - x0) / CHIP, 4), round((y - y0) / CHIP, 4)] for x, y in pts],
            },
            "layers": {
                "forest2020_pct": round(float(forest2020[m].mean()) * 100, 1),
                "treecover2000_mean": round(float(tc[m].mean()), 1),
                "loss_post2020_pct": round(float(post[m].mean()) * 100, 1),
                "loss_pre2021_pct": round(float(pre[m].mean()) * 100, 1),
                "loss_years": loss_years,
                "loss_by_year_pct": {str(int(v) + 2000): round(float((ly[m] == v).mean()) * 100, 1)
                                     for v in np.unique(ly[m]) if v > 0},
            },
            "series": series,
        })
    return {k: v for k, v in ship.items() if k not in ("season", "counts", "hansen_tile")} | {
        "bbox": list(ship["bbox"]), "plots": plots, "grid": grid_meta,
        "scenes": [{"year": d["year"], "date": d["date"], "scene": d["item"]} for d in dates],
    }


def main():
    rng = random.Random(2027)
    OUT.mkdir(parents=True, exist_ok=True)
    data = {"generated": "2026-12-30", "demo": True,
            "sources": {
                "sentinel2": "Contains modified Copernicus Sentinel data 2019-2026, via AWS Earth Search STAC (sentinel-2-l2a)",
                "forest_baseline": "Hansen/UMD/Google/USGS/NASA GFC-2024-v1.12 treecover2000 >= 30% minus loss to 2020 (proxy for JRC GFC2020)",
                "loss": "Hansen/UMD GFC-2024-v1.12 lossyear",
            },
            "shipments": [build(s, rng) for s in SHIPMENTS]}
    (OUT / "shipments.json").write_text(json.dumps(data, indent=1))
    print("wrote", OUT / "shipments.json")


if __name__ == "__main__":
    main()
