"""FastAPI app. Public demo, no login. Uploads are rate limited and capped."""
from __future__ import annotations

import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, Field

from . import __version__
from .config import load_settings
from .dossier import build_context, render_html, render_pdf
from .ledger import CapExceeded
from .service import SAFE_ID, Service

YEARS_OK = {2019, 2020, 2022, 2024, 2026}


class SignOff(BaseModel):
    reviewer: str = Field(min_length=1, max_length=80)
    decision: str
    note: str = Field(default="", max_length=1000)


class RateLimit:
    def __init__(self, per_min: int):
        self.per_min = per_min
        self.hits: dict[str, deque] = defaultdict(deque)

    def check(self, key: str) -> None:
        now = time.monotonic()
        q = self.hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.per_min:
            raise HTTPException(429, "Too many requests from this address; wait a minute.")
        q.append(now)


def create_app(service: Service | None = None) -> FastAPI:
    settings = service.s if service else load_settings()
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc = service or Service(settings)
        svc.seed_demo()
        state["svc"] = svc
        yield

    app = FastAPI(title="Understory API", version=__version__, lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_methods=["GET", "POST"],
                       allow_headers=["*"])
    writes = RateLimit(20)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        return resp

    def svc() -> Service:
        return state["svc"]

    def ip(request: Request) -> str:
        return (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0]

    def need_id(x: str) -> str:
        if not SAFE_ID.match(x):
            raise HTTPException(400, "bad id")
        return x

    @app.get("/api/health")
    def health():
        return {"ok": True, "version": __version__}

    @app.get("/api/config")
    def config():
        s = svc().s
        return {"model": s.model, "provider": s.provider, "base_url": s.base_url, "mode": svc().client.mode,
                "samples": s.samples, "daily_token_cap": s.daily_token_cap,
                "live_tokens_today": svc().ledger.used_today("live"),
                "prices_per_m": {"input": s.price_in_per_m, "cached": s.price_cached_per_m, "output": s.price_out_per_m}}

    @app.get("/api/shipments")
    def shipments():
        return svc().shipments()

    @app.get("/api/shipments/{sid}")
    def shipment(sid: str):
        sh = svc().shipment(need_id(sid))
        if sh is None:
            raise HTTPException(404, "shipment not found")
        return sh

    @app.post("/api/shipments")
    async def upload(request: Request, file: UploadFile = File(...), name: str = Form(""), commodity: str = Form("coffee"),
                     country: str = Form(""), supplier: str = Form("")):
        writes.check(ip(request))
        raw = await file.read(2_000_001)
        try:
            return svc().ingest(name, commodity, file.filename or "upload.geojson", raw, country, supplier)
        except (ValueError, UnicodeDecodeError, KeyError, TypeError) as e:
            raise HTTPException(422, f"could not read plots: {str(e)[:200]}") from e

    @app.post("/api/shipments/{sid}/run")
    def run(request: Request, sid: str):
        writes.check(ip(request))
        try:
            return svc().run_shipment(need_id(sid))
        except KeyError as e:
            raise HTTPException(404, "shipment not found") from e
        except CapExceeded as e:
            raise HTTPException(429, str(e)) from e

    @app.get("/api/plots/{pid}")
    def plot(pid: str):
        p = svc().plot(need_id(pid))
        if p is None:
            raise HTTPException(404, "plot not found")
        return p

    @app.post("/api/plots/{pid}/second-look")
    def second_look(request: Request, pid: str):
        writes.check(ip(request))
        try:
            return svc().second_look(need_id(pid))
        except KeyError as e:
            raise HTTPException(404, "plot not found") from e
        except ValueError as e:
            raise HTTPException(409, str(e)) from e
        except CapExceeded as e:
            raise HTTPException(429, str(e)) from e

    @app.post("/api/plots/{pid}/evidence")
    async def add_evidence(request: Request, pid: str, file: UploadFile = File(...), kind: str = Form("photo")):
        writes.check(ip(request))
        raw = await file.read(8_000_001)
        if len(raw) > 8_000_000:
            raise HTTPException(413, "file too large (8 MB max)")
        if kind not in ("photo", "document"):
            raise HTTPException(400, "kind must be photo or document")
        if raw[:3] != b"\xff\xd8\xff" and raw[:8] != b"\x89PNG\r\n\x1a\n":
            raise HTTPException(415, "send a JPEG or PNG")
        try:
            return svc().add_evidence(need_id(pid), file.filename or "upload", raw, kind=kind)
        except KeyError as e:
            raise HTTPException(404, "plot not found") from e
        except CapExceeded as e:
            raise HTTPException(429, str(e)) from e

    @app.get("/api/plots/{pid}/request")
    def request_letter(pid: str, lang: str | None = None):
        try:
            return svc().request(need_id(pid), lang)
        except KeyError as e:
            raise HTTPException(404, "plot not found") from e

    @app.post("/api/plots/{pid}/signoff")
    def signoff(request: Request, pid: str, body: SignOff):
        writes.check(ip(request))
        try:
            return svc().signoff(need_id(pid), body.reviewer, body.decision, body.note)
        except KeyError as e:
            raise HTTPException(404, "plot not found") from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/api/chips/{pid}/{year}/{kind}.png")
    def chip(pid: str, year: int, kind: str):
        if year not in YEARS_OK or kind not in ("rgb", "ndvi"):
            raise HTTPException(404, "no such chip")
        p = svc().chip_dir(need_id(pid)) / f"{year}_{kind}.png"
        if not p.exists():
            raise HTTPException(404, "no such chip")
        return FileResponse(p, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/api/aoi/{aoi_id}/{year}.png")
    def aoi_image(aoi_id: str, year: int):
        if year not in YEARS_OK or not SAFE_ID.match(aoi_id):
            raise HTTPException(404, "no such image")
        p = svc().s.data_dir / "demo" / "aoi" / aoi_id / f"{year}_rgb.png"
        if not p.exists():
            raise HTTPException(404, "no such image")
        return FileResponse(p, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})

    def _dossier_ctx(sid: str):
        sh = svc().shipment(need_id(sid))
        if sh is None:
            raise HTTPException(404, "shipment not found")
        rows = svc().ledger.rows([p["id"] for p in sh["plots"]], limit=5000)
        return build_context(sh, rows, svc().chip_dir, svc().s)

    @app.get("/api/shipments/{sid}/dossier.html", response_class=HTMLResponse)
    def dossier_html(sid: str):
        return render_html(_dossier_ctx(sid))

    pdf_cache: dict[str, bytes] = {}

    @app.get("/api/shipments/{sid}/dossier.pdf")
    def dossier_pdf(sid: str):
        import hashlib
        import re as _re

        html = render_html(_dossier_ctx(sid))
        key = hashlib.sha256(_re.sub(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC", "", html).encode()).hexdigest()
        pdf = pdf_cache.get(key)
        if pdf is None:
            pdf = render_pdf(html)
            if len(pdf_cache) > 16:
                pdf_cache.clear()
            pdf_cache[key] = pdf
        return Response(pdf, media_type="application/pdf",
                        headers={"Content-Disposition": f'inline; filename="understory-{sid}.pdf"'})

    @app.get("/api/eval")
    def evaluation():
        return svc().evaluate()

    @app.get("/api/usage")
    def usage():
        return {"summary": svc().ledger.summary(), "recent": svc().ledger.rows(limit=50)}

    return app


app = create_app()
