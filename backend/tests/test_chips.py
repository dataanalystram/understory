import numpy as np
import pytest

from understory.chips import (
    aois,
    build_plot_assets,
    chip_bbox_from_polygon,
    cloud_fraction,
    colour_ndvi,
    decode_ndvi8,
    haversine_m,
    ndvi,
    ndvi_trend,
    polygon_mask,
)
from understory.config import DATA_DIR


def test_ndvi_math_and_zero_division():
    nir = np.array([[3000, 0], [2000, 1000]])
    red = np.array([[1000, 0], [2000, 3000]])
    v = ndvi(nir, red)
    assert v[0, 0] == pytest.approx(0.5)
    assert np.isnan(v[0, 1])
    assert v[1, 0] == pytest.approx(0.0)
    assert v[1, 1] == pytest.approx(-0.5)


def test_ndvi8_roundtrip():
    a = np.array([[0, 128, 255]], dtype="uint8")
    d = decode_ndvi8(a)
    assert np.isnan(d[0, 0]) and d[0, 1] == pytest.approx(0.0039, abs=1e-3) and d[0, 2] == pytest.approx(1.0)


def s(vals, clouds=None):
    years = [2019, 2020, 2022, 2024, 2026]
    clouds = clouds or [0] * 5
    return [{"year": y, "ndvi_mean": v, "cloud_frac": c} for y, v, c in zip(years, vals, clouds)]


def test_trend_labels():
    assert ndvi_trend(s([0.8, 0.82, 0.81, 0.83, 0.8]))["label"] == "stable"
    t = ndvi_trend(s([0.74, 0.73, 0.70, 0.72, 0.49]))
    assert t["label"] == "sharp_drop" and t["drop"] == pytest.approx(0.25)
    assert ndvi_trend(s([0.8, 0.8, 0.72, 0.75, 0.76]))["label"] == "declining"
    assert ndvi_trend(s([0.5, 0.5, 0.6, 0.62, 0.7]))["label"] == "increasing"
    # cloudy after-years are ignored
    assert ndvi_trend(s([0.8, 0.8, 0.2, 0.2, 0.2], [0, 0, 0.9, 0.9, 0.9]))["label"] == "unclear"


def test_colour_and_masks():
    img = colour_ndvi(np.array([[np.nan, 0.0, 0.9]]))
    assert img.shape == (1, 3, 3) and img.dtype == np.uint8
    assert tuple(img[0, 2]) == (31, 91, 58)
    m = polygon_mask([(1, 1), (8, 1), (8, 8), (1, 8)], 10, 10)
    assert 40 < m.sum() < 70
    scl = np.array([[4, 8], [9, 0]])
    assert cloud_fraction(scl) == 0.75
    assert chip_bbox_from_polygon([[0.4, 0.4], [0.6, 0.5]], pad=0.1) == pytest.approx((0.3, 0.3, 0.7, 0.6))
    assert haversine_m(0, 0, 0, 1) == pytest.approx(111_195, rel=1e-3)


def test_uploaded_plot_matches_bundled_stats(tmp_path):
    import json

    data = json.loads((DATA_DIR / "demo" / "shipments.json").read_text())
    ship = data["shipments"][0]
    plot = next(p for p in ship["plots"] if p["demo_truth"] == "real")
    aoi = next(a for a in aois(DATA_DIR) if a.id == ship["id"])
    lon, lat = plot["geometry"]["coordinates"][0][0]
    assert aoi.contains(lon, lat)
    out = build_plot_assets({"id": "T1", "geometry": plot["geometry"]}, aoi, tmp_path / "T1")
    assert out["layers"]["loss_post2020_pct"] == pytest.approx(plot["layers"]["loss_post2020_pct"], abs=8)
    assert [x["year"] for x in out["series"]] == [2019, 2020, 2022, 2024, 2026]
    for y, ref in zip(out["series"], plot["series"]):
        assert y["ndvi_mean"] == pytest.approx(ref["ndvi_mean"], abs=0.03)
    assert (tmp_path / "T1" / "2026_rgb.png").exists() and (tmp_path / "T1" / "2020_ndvi.png").exists()
