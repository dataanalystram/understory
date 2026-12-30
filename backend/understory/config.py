"""Runtime settings, all from environment variables. Secrets are never logged."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
DATA_DIR = PKG_DIR.parent / "data"

DEFAULT_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
DEFAULT_MODEL = "nvidia/Nemotron-3.5-Super-VL"


def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    api_key: str | None = field(default=None, repr=False)
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    mode: str = "fixture"  # "fixture" or "live"
    daily_token_cap: int = 2_000_000
    price_in_per_m: float = 0.30
    price_cached_per_m: float = 0.06
    price_out_per_m: float = 0.90
    db_path: str = str(DATA_DIR / "understory.sqlite3")
    data_dir: Path = DATA_DIR
    cors_origins: tuple[str, ...] = ("*",)
    max_upload_plots: int = 60
    samples: int = 2

    @property
    def provider(self) -> str:
        return "Nebius Token Factory"

    @property
    def live(self) -> bool:
        return self.mode == "live" and bool(self.api_key)


def load_settings() -> Settings:
    key = os.environ.get("NEBIUS_API_KEY") or None
    mode = os.environ.get("UNDERSTORY_MODE", "live" if key else "fixture").lower()
    if mode not in {"fixture", "live"}:
        mode = "fixture"
    origins = tuple(o.strip() for o in os.environ.get("CORS_ORIGINS", "*").split(",") if o.strip())
    return Settings(
        api_key=key,
        base_url=os.environ.get("NEBIUS_BASE_URL", DEFAULT_BASE_URL),
        model=os.environ.get("UNDERSTORY_MODEL", DEFAULT_MODEL),
        mode=mode,
        daily_token_cap=int(_f("DAILY_TOKEN_CAP", 2_000_000)),
        price_in_per_m=_f("PRICE_IN_PER_M", 0.30),
        price_cached_per_m=_f("PRICE_CACHED_PER_M", 0.06),
        price_out_per_m=_f("PRICE_OUT_PER_M", 0.90),
        db_path=os.environ.get("UNDERSTORY_DB", str(DATA_DIR / "understory.sqlite3")),
        cors_origins=origins or ("*",),
    )
