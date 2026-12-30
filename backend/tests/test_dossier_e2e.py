import json

from fastapi.testclient import TestClient

from understory.api import create_app
from understory.config import DATA_DIR
from understory.service import Service, parse_plots


def demo_plot(pid):
    data = json.loads((DATA_DIR / "demo" / "shipments.json").read_text())
    return next(p for s in data["shipments"] for p in s["plots"] if p["id"] == pid)


def test_parse_csv_and_geojson():
    rows = parse_plots("plots.csv", b"id,lat,lon,area_ha\nA,14.73,-88.06,2\nB,14.74,-88.05,\n")
    assert len(rows) == 2 and rows[0]["ref"] == "A" and rows[0]["geometry"]["type"] == "Polygon"
    gj = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"id": "p1"},
          "geometry": {"type": "Point", "coordinates": [-6.42, 5.97]}}]}
    assert parse_plots("x.geojson", json.dumps(gj).encode())[0]["ref"] == "p1"
    for bad in (b"id,lat,lon\nA,99,0\n", b"id,lat\nA,1\n", b'{"type":"FeatureCollection","features":[{"geometry":{"type":"LineString","coordinates":[]}}]}'):
        try:
            parse_plots("f.csv" if bad[:1] != b"{" else "f.geojson", bad)
        except ValueError:
            continue
        raise AssertionError("bad input accepted")


def test_end_to_end_upload_screen_verdict_dossier(settings):
    svc = Service(settings)
    app = create_app(svc)
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"id": "farm-a"}, "geometry": demo_plot("HN-002")["geometry"]},
        {"type": "Feature", "properties": {"id": "farm-b"}, "geometry": demo_plot("HN-001")["geometry"]},
        {"type": "Feature", "properties": {"id": "farm-c"}, "geometry": demo_plot("HN-006")["geometry"]},
    ]}
    with TestClient(app) as c:
        r = c.post("/api/shipments", files={"file": ("lot.geojson", json.dumps(fc), "application/geo+json")},
                   data={"name": "E2E lot", "commodity": "coffee"})
        assert r.status_code == 200, r.text
        sid = r.json()["id"]
        assert r.json()["aoi"] == "hn-coffee-2027-01"
        sh = c.get(f"/api/shipments/{sid}").json()
        screens = {p["ref"]: p["screen"] for p in sh["plots"]}
        assert screens["farm-a"]["flagged"] and screens["farm-b"]["flagged"] and not screens["farm-c"]["flagged"]
        assert c.post(f"/api/shipments/{sid}/run").json()["second_looks"] == 2
        plots = {p["ref"]: p for p in c.get(f"/api/shipments/{sid}").json()["plots"]}
        assert plots["farm-a"]["verdict"]["final"] == "real_clearing"
        assert plots["farm-b"]["verdict"]["final"] == "likely_false_positive"
        pid = plots["farm-a"]["id"]
        assert c.get(f"/api/chips/{pid}/2026/rgb.png").status_code == 200
        so = c.post(f"/api/plots/{pid}/signoff", json={"reviewer": "R. Somaraju", "decision": "accept", "note": "Clear opening"})
        assert so.status_code == 200
        html = c.get(f"/api/shipments/{sid}/dossier.html").text
        for needle in ("not a compliance determination", "nvidia/Nemotron-3.5-Super-VL", "Nebius Token Factory",
                       "FIXTURE MODE", "sha256", "Accepted the second look", "Copernicus Sentinel"):
            assert needle in html, needle
        pdf = c.get(f"/api/shipments/{sid}/dossier.pdf")
        assert pdf.status_code == 200 and pdf.content[:5] == b"%PDF-" and len(pdf.content) > 20_000


def test_api_guards(settings):
    with TestClient(create_app(Service(settings))) as c:
        assert c.get("/api/health").json()["ok"]
        assert c.get("/api/config").json()["mode"] == "fixture"
        assert c.get("/api/plots/..%2F..%2Fetc").status_code in (400, 404)
        assert c.get("/api/chips/HN-001/2018/rgb.png").status_code == 404
        assert c.get("/api/chips/HN-001/2020/rgb.png").status_code == 200
        assert c.post("/api/plots/HN-006/second-look").status_code == 409  # clear plots get no second look
        assert c.post("/api/plots/HN-001/signoff", json={"reviewer": "x", "decision": "ship-it"}).status_code == 422
        r = c.post("/api/plots/HN-001/evidence", files={"file": ("a.txt", b"hello", "text/plain")}, data={"kind": "photo"})
        assert r.status_code == 415
        ev = c.get("/api/eval").json()
        assert ev["recall_floor_pct"] == 100.0 and ev["real_missed"] == 0
        assert any(f["plot_id"] == "HN-019" and f["severity"] == "caught" for f in ev["failures"])
        codes = [c.post("/api/shipments/nope/run").status_code for _ in range(25)]
        assert 429 in codes
