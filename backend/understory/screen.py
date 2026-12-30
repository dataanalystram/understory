"""Deterministic screening: the first pass every importer already runs.

A plot is flagged when it overlaps the 2020 forest baseline. The second look (agent.py)
only ever runs on flagged plots.
"""
from __future__ import annotations

import math

import numpy as np

FLAG_FOREST_PCT = 10.0  # overlap with the 2020 forest baseline that triggers a flag
POINT_MAX_HA = 4.0  # EUDR Art. 2(28): plots over 4 ha need a polygon, not a point

_A = 6378137.0  # WGS84


def ring_area_m2(ring: list[list[float]]) -> float:
    """Geodesic-ish polygon area on the WGS84 sphere (spherical excess), good to <0.5% for farm plots."""
    if len(ring) < 4:
        raise ValueError("a polygon ring needs at least 4 positions (closed)")
    total = 0.0
    n = len(ring)
    for i in range(n - 1):
        lon1, lat1 = map(math.radians, ring[i])
        lon2, lat2 = map(math.radians, ring[i + 1])
        total += (lon2 - lon1) * (2 + math.sin(lat1) + math.sin(lat2))
    return abs(total * _A * _A / 2.0)


def area_ha(geometry: dict) -> float:
    if geometry.get("type") == "Point":
        return 0.0
    if geometry.get("type") != "Polygon":
        raise ValueError("only Polygon or Point geometries are accepted")
    outer = ring_area_m2(geometry["coordinates"][0])
    holes = sum(ring_area_m2(r) for r in geometry["coordinates"][1:])
    return round((outer - holes) / 10_000, 3)


def zonal_fraction(layer: np.ndarray, mask: np.ndarray) -> float:
    """Share of masked pixels where `layer` is true."""
    if layer.shape != mask.shape:
        raise ValueError("layer and mask must share a grid")
    n = int(mask.sum())
    return 0.0 if n == 0 else float(layer[mask].sum()) / n


def forest_2020(treecover2000: np.ndarray, lossyear: np.ndarray, min_cover: int = 30) -> np.ndarray:
    """Proxy 2020 forest: tree cover >= min_cover in 2000 and not lost in 2001-2020."""
    return (treecover2000 >= min_cover) & ((lossyear == 0) | (lossyear > 20))


def layer_stats(treecover2000: np.ndarray, lossyear: np.ndarray, mask: np.ndarray) -> dict:
    f = forest_2020(treecover2000, lossyear)
    post = lossyear > 20
    pre = (lossyear > 0) & (lossyear <= 20)
    vals, counts = np.unique(lossyear[mask], return_counts=True)
    n = max(int(mask.sum()), 1)
    by_year = {str(int(v) + 2000): round(100 * c / n, 1) for v, c in zip(vals, counts) if v > 0}
    return {
        "forest2020_pct": round(100 * zonal_fraction(f, mask), 1),
        "treecover2000_mean": round(float(treecover2000[mask].mean()) if mask.any() else 0.0, 1),
        "loss_post2020_pct": round(100 * zonal_fraction(post, mask), 1),
        "loss_pre2021_pct": round(100 * zonal_fraction(pre, mask), 1),
        "loss_years": sorted(int(y) for y in by_year),
        "loss_by_year_pct": by_year,
    }


def screen_plot(plot: dict) -> dict:
    """Turn layer statistics into the deterministic first-pass result."""
    layers = plot.get("layers")
    issues: list[str] = []
    geom = plot.get("geometry") or {}
    ha = plot.get("area_ha")
    if ha is None and geom:
        ha = area_ha(geom)
    if geom.get("type") == "Point" and (plot.get("declared_area_ha") or 0) > POINT_MAX_HA:
        issues.append("plot over 4 ha supplied as a point; EUDR needs a polygon")
    if not layers:
        return {"status": "no_data", "flagged": False, "reasons": ["no baseline layers for this location"],
                "issues": issues, "area_ha": ha}
    reasons = []
    flagged = False
    if layers["forest2020_pct"] >= FLAG_FOREST_PCT:
        flagged = True
        reasons.append(f"{layers['forest2020_pct']:.0f}% of the plot is forest in the 2020 baseline")
    if layers["loss_post2020_pct"] > 0:
        flagged = True
        yrs = ", ".join(str(y) for y in layers["loss_years"] if y > 2020)
        reasons.append(f"tree-cover loss after 2020 on {layers['loss_post2020_pct']:.0f}% of the plot ({yrs})")
    if not flagged:
        reasons.append("no overlap with the 2020 forest baseline and no post-2020 loss")
    return {
        "status": "flagged" if flagged else "clear",
        "flagged": flagged,
        "forest2020_pct": layers["forest2020_pct"],
        "loss_post2020_pct": layers["loss_post2020_pct"],
        "reasons": reasons,
        "issues": issues,
        "area_ha": ha,
    }
