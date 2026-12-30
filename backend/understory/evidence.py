"""Evidence room: photo EXIF GPS against the plot polygon, document reading, and requests to the cooperative."""
from __future__ import annotations

import io
import math
from typing import Any

from PIL import Image

GPS_IFD = 0x8825
EXIF_IFD = 0x8769
TOLERANCE_M = 30.0  # phone GPS error budget


def _to_deg(dms: Any, ref: str | None) -> float:
    d, m, s = (float(x) for x in dms)
    v = d + m / 60.0 + s / 3600.0
    return -v if ref in ("S", "W") else v


def exif_gps(data: bytes) -> dict | None:
    try:
        img = Image.open(io.BytesIO(data))
        ex = img.getexif()
    except Exception:  # not an image or unreadable EXIF
        return None
    gps = ex.get_ifd(GPS_IFD)
    if not gps or 2 not in gps or 4 not in gps:
        return None
    try:
        lat = _to_deg(gps[2], gps.get(1))
        lon = _to_deg(gps[4], gps.get(3))
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    taken = ex.get_ifd(EXIF_IFD).get(36867) or ex.get(306)
    return {"lat": round(lat, 7), "lon": round(lon, 7), "taken_at": str(taken) if taken else None}


def point_in_ring(lon: float, lat: float, ring: list[list[float]]) -> bool:
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if (yi > lat) != (yj > lat) and lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-15) + xi:
            inside = not inside
        j = i
    return inside


def distance_to_ring_m(lon: float, lat: float, ring: list[list[float]]) -> float:
    """Shortest distance from a point to the ring edges, in metres (local equirectangular)."""
    k = 111_320.0
    kx = k * math.cos(math.radians(lat))
    px, py = 0.0, 0.0
    best = float("inf")
    pts = [((x - lon) * kx, (y - lat) * k) for x, y in ring]
    for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]):
        dx, dy = bx - ax, by - ay
        L = dx * dx + dy * dy
        t = 0.0 if L == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L))
        cx, cy = ax + t * dx, ay + t * dy
        best = min(best, math.hypot(cx - px, cy - py))
    return best


def check_photo_location(data: bytes, geometry: dict) -> dict:
    gps = exif_gps(data)
    if gps is None:
        return {"status": "no_gps", "message": "Photo carries no GPS position; ask for a geotagged photo."}
    ring = geometry["coordinates"][0]
    inside = point_in_ring(gps["lon"], gps["lat"], ring)
    dist = 0.0 if inside else distance_to_ring_m(gps["lon"], gps["lat"], ring)
    if inside:
        status, msg = "inside", "Photo was taken inside the plot boundary."
    elif dist <= TOLERANCE_M:
        status, msg = "edge", f"Photo was taken {dist:.0f} m outside the boundary, within GPS error."
    else:
        status, msg = "outside", f"Photo was taken {dist:.0f} m outside the plot. It cannot support this plot."
    return {"status": status, "distance_m": round(dist, 1), "message": msg, **gps}


TEMPLATES = {
    "es": ("Solicitud de evidencia para la parcela {pid}",
           "Estimados/as de {supplier}:\n\nUn mapa satelital marcó la parcela {pid} ({area} ha) por posible cobertura "
           "forestal en 2020. Nuestra revisión de imágenes Sentinel-2 indica: {finding}. Para cerrar la revisión les "
           "pedimos, si es posible:\n{asks}\n\nPueden responder con fotos tomadas con el GPS del teléfono activado, "
           "dentro del límite de la parcela. Gracias por su apoyo.\n"),
    "fr": ("Demande de preuves pour la parcelle {pid}",
           "Madame, Monsieur ({supplier}),\n\nUne carte satellitaire a signalé la parcelle {pid} ({area} ha) pour un "
           "possible couvert forestier en 2020. Notre examen des images Sentinel-2 indique : {finding}. Pour clore "
           "l'examen, merci de nous transmettre si possible :\n{asks}\n\nMerci d'envoyer des photos prises avec le GPS "
           "du téléphone activé, à l'intérieur de la parcelle. Merci de votre aide.\n"),
    "en": ("Evidence request for plot {pid}",
           "Dear {supplier},\n\nA satellite map flagged plot {pid} ({area} ha) for possible forest cover in 2020. Our "
           "review of Sentinel-2 imagery found: {finding}. To close the review, please send if you can:\n{asks}\n\n"
           "Please send photos taken with phone GPS switched on, from inside the plot boundary. Thank you.\n"),
}
FINDINGS = {
    "es": {"likely_false_positive": "dosel de sombra estable, sin señales de tala después de 2020",
           "real_clearing": "posible apertura del dosel después de 2020",
           "insufficient_evidence": "señales contradictorias que no podemos resolver desde el satélite"},
    "fr": {"likely_false_positive": "un couvert d'ombrage stable, sans signe de défrichement après 2020",
           "real_clearing": "une possible ouverture du couvert après 2020",
           "insufficient_evidence": "des signaux contradictoires impossibles à trancher par satellite"},
    "en": {"likely_false_positive": "stable shade canopy with no sign of clearing after 2020",
           "real_clearing": "a possible canopy opening after 2020",
           "insufficient_evidence": "conflicting signals we cannot settle from satellite imagery"},
}
ASKS = {
    "es": ["Dos fotos geoetiquetadas bajo el dosel", "Declaración de uso del suelo de la cooperativa",
           "Fecha de siembra o renovación de la parcela"],
    "fr": ["Deux photos géolocalisées sous le couvert", "Déclaration d'usage des terres de la coopérative",
           "Date de plantation ou de régénération de la parcelle"],
    "en": ["Two geotagged photos under the canopy", "The cooperative's land-use declaration",
           "Planting or renovation date for the plot"],
}


def request_letter(plot: dict, shipment: dict, final: str, language: str | None = None) -> dict:
    lang = language if language in TEMPLATES else shipment.get("language", "en")
    if lang not in TEMPLATES:
        lang = "en"
    subj, body = TEMPLATES[lang]
    asks = "\n".join(f"  - {a}" for a in ASKS[lang])
    return {
        "language": lang,
        "subject": subj.format(pid=plot["id"]),
        "body": body.format(pid=plot["id"], area=plot.get("area_ha"), supplier=shipment.get("supplier", ""),
                            finding=FINDINGS[lang].get(final, FINDINGS[lang]["insufficient_evidence"]), asks=asks),
        "note": "Template text. Review before sending; Understory never sends messages itself.",
    }
