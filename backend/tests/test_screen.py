import math

import numpy as np
import pytest

from understory.screen import area_ha, forest_2020, layer_stats, ring_area_m2, screen_plot, zonal_fraction


def square(lon, lat, side_m):
    d_lat = side_m / 111_320
    d_lon = side_m / (111_320 * math.cos(math.radians(lat)))
    return [[lon, lat], [lon + d_lon, lat], [lon + d_lon, lat + d_lat], [lon, lat + d_lat], [lon, lat]]


@pytest.mark.parametrize("lat", [0.0, 5.9, 14.7, 45.0])
def test_one_hectare_square(lat):
    assert ring_area_m2(square(-6.4, lat, 100)) == pytest.approx(10_000, rel=0.01)


def test_area_with_hole():
    outer = square(-88.0, 14.7, 200)
    hole = square(-87.9995, 14.7005, 50)
    assert area_ha({"type": "Polygon", "coordinates": [outer, hole]}) == pytest.approx(4.0 - 0.25, rel=0.02)


def test_area_rejects_bad_geometry():
    with pytest.raises(ValueError):
        area_ha({"type": "LineString", "coordinates": []})
    with pytest.raises(ValueError):
        ring_area_m2([[0, 0], [1, 1], [0, 0]])


def test_zonal_fraction_and_forest_proxy():
    tc = np.array([[80, 10], [50, 90]], dtype="uint8")
    ly = np.array([[0, 0], [12, 23]], dtype="uint8")  # 2012 loss (before cut-off), 2023 loss (after)
    f = forest_2020(tc, ly)
    assert f.tolist() == [[True, False], [False, True]]
    mask = np.ones_like(f, dtype=bool)
    assert zonal_fraction(f, mask) == 0.5
    assert zonal_fraction(f, np.zeros_like(mask)) == 0.0
    st = layer_stats(tc, ly, mask)
    assert st["forest2020_pct"] == 50.0
    assert st["loss_post2020_pct"] == 25.0
    assert st["loss_pre2021_pct"] == 25.0
    assert st["loss_years"] == [2012, 2023]
    with pytest.raises(ValueError):
        zonal_fraction(f, np.ones((3, 3), dtype=bool))


def test_screen_flags():
    base = {"geometry": {"type": "Polygon", "coordinates": [square(-88, 14.7, 100)]}}
    clear = screen_plot(base | {"layers": {"forest2020_pct": 3.0, "loss_post2020_pct": 0.0, "loss_years": []}})
    assert clear["status"] == "clear" and not clear["flagged"]
    ff = screen_plot(base | {"layers": {"forest2020_pct": 88.0, "loss_post2020_pct": 0.0, "loss_years": []}})
    assert ff["flagged"] and "88% of the plot" in ff["reasons"][0]
    real = screen_plot(base | {"layers": {"forest2020_pct": 4.0, "loss_post2020_pct": 30.0, "loss_years": [2019, 2023]}})
    assert real["flagged"] and "2023" in real["reasons"][0]
    assert screen_plot(base)["status"] == "no_data"


def test_point_over_four_hectares_needs_polygon():
    r = screen_plot({"geometry": {"type": "Point", "coordinates": [-88, 14.7]}, "declared_area_ha": 6})
    assert any("4 ha" in i for i in r["issues"])
