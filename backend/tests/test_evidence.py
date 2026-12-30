import io

from PIL import Image

from understory.evidence import check_photo_location, distance_to_ring_m, exif_gps, point_in_ring, request_letter

RING = [[-88.0600, 14.7300], [-88.0585, 14.7300], [-88.0585, 14.7315], [-88.0600, 14.7315], [-88.0600, 14.7300]]


def jpeg_with_gps(lon, lat):
    def dms(x):
        x = abs(x)
        d = int(x)
        m = int((x - d) * 60)
        return (float(d), float(m), round(((x - d) * 60 - m) * 60, 4))

    ex = Image.Exif()
    ex[0x8825] = {1: "N" if lat >= 0 else "S", 2: dms(lat), 3: "E" if lon >= 0 else "W", 4: dms(lon)}
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (60, 90, 60)).save(buf, "JPEG", exif=ex)
    return buf.getvalue()


def test_exif_roundtrip_signs():
    g = exif_gps(jpeg_with_gps(-88.05925, 14.73075))
    assert abs(g["lon"] + 88.05925) < 1e-5 and abs(g["lat"] - 14.73075) < 1e-5


def test_no_gps_and_not_an_image():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "JPEG")
    assert exif_gps(buf.getvalue()) is None
    assert exif_gps(b"not an image") is None
    assert check_photo_location(buf.getvalue(), {"coordinates": [RING]})["status"] == "no_gps"


def test_point_in_polygon_and_distance():
    assert point_in_ring(-88.0592, 14.7307, RING)
    assert not point_in_ring(-88.0570, 14.7307, RING)
    d = distance_to_ring_m(-88.0570, 14.7307, RING)
    assert 150 < d < 175  # 0.0015 deg of longitude at 14.7N ~ 161 m


def test_photo_location_statuses():
    g = {"coordinates": [RING]}
    assert check_photo_location(jpeg_with_gps(-88.0592, 14.7307), g)["status"] == "inside"
    assert check_photo_location(jpeg_with_gps(-88.05835, 14.7307), g)["status"] == "edge"
    out = check_photo_location(jpeg_with_gps(-88.0550, 14.7307), g)
    assert out["status"] == "outside" and out["distance_m"] > 300


def test_request_letters_are_localised():
    plot = {"id": "HN-001", "area_ha": 2.1}
    es = request_letter(plot, {"language": "es", "supplier": "Coop"}, "likely_false_positive")
    assert es["language"] == "es" and "parcela HN-001" in es["subject"] and "dosel de sombra" in es["body"]
    fr = request_letter(plot, {"language": "fr", "supplier": "Coop"}, "insufficient_evidence")
    assert "parcelle" in fr["subject"]
    assert request_letter(plot, {"language": "xx"}, "real_clearing")["language"] == "en"
