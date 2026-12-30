"""Token usage ledger, cost maths and the daily token cap."""
from __future__ import annotations

import datetime as dt

from .config import Settings
from .db import DB


class CapExceeded(RuntimeError):
    """Raised before a call that would push today's tokens over the cap."""


def cost_usd(s: Settings, prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> float:
    if min(prompt_tokens, completion_tokens, cached_tokens) < 0:
        raise ValueError("token counts must be non-negative")
    cached = min(cached_tokens, prompt_tokens)
    fresh = prompt_tokens - cached
    return round(
        fresh * s.price_in_per_m / 1e6 + cached * s.price_cached_per_m / 1e6 + completion_tokens * s.price_out_per_m / 1e6,
        8,
    )


def today(now: dt.datetime | None = None) -> str:
    return (now or dt.datetime.now(dt.UTC)).strftime("%Y-%m-%d")


class Ledger:
    def __init__(self, db: DB, settings: Settings):
        self.db = db
        self.s = settings

    def used_today(self, mode: str | None = None, day: str | None = None) -> int:
        day = day or today()
        if mode:
            rows = self.db.q("SELECT COALESCE(SUM(prompt_tokens+completion_tokens),0) t FROM usage WHERE day=? AND mode=?", (day, mode))
        else:
            rows = self.db.q("SELECT COALESCE(SUM(prompt_tokens+completion_tokens),0) t FROM usage WHERE day=?", (day,))
        return int(rows[0]["t"])

    def check(self, estimate_tokens: int, mode: str) -> None:
        """Only live calls spend money, so only live calls count against the cap."""
        if mode != "live":
            return
        used = self.used_today("live")
        if used + estimate_tokens > self.s.daily_token_cap:
            raise CapExceeded(f"daily token cap reached ({used:,} of {self.s.daily_token_cap:,} used today)")

    def record(self, *, plot_id: str | None, purpose: str, mode: str, prompt_tokens: int, completion_tokens: int,
               cached_tokens: int = 0, latency_ms: int = 0, request_id: str | None = None) -> dict:
        now = dt.datetime.now(dt.UTC)
        c = cost_usd(self.s, prompt_tokens, completion_tokens, cached_tokens)
        row = dict(ts=now.isoformat(timespec="seconds"), day=today(now), plot_id=plot_id, purpose=purpose, model=self.s.model,
                   mode=mode, prompt_tokens=prompt_tokens, cached_tokens=cached_tokens, completion_tokens=completion_tokens,
                   cost_usd=c, latency_ms=latency_ms, request_id=request_id)
        with self.db.tx() as conn:
            conn.execute(
                "INSERT INTO usage (ts, day, plot_id, purpose, model, mode, prompt_tokens, cached_tokens, completion_tokens,"
                " cost_usd, latency_ms, request_id) VALUES (:ts,:day,:plot_id,:purpose,:model,:mode,:prompt_tokens,"
                ":cached_tokens,:completion_tokens,:cost_usd,:latency_ms,:request_id)", row)
        return row

    def rows(self, plot_ids: list[str] | None = None, limit: int = 500) -> list[dict]:
        if plot_ids:
            ph = ",".join("?" for _ in plot_ids)
            rs = self.db.q(f"SELECT * FROM usage WHERE plot_id IN ({ph}) ORDER BY id LIMIT ?", (*plot_ids, limit))  # nosec B608
        else:
            rs = self.db.q("SELECT * FROM usage ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(r) for r in rs]

    def summary(self, plot_ids: list[str] | None = None) -> dict:
        rs = self.rows(plot_ids, limit=100_000)
        out = {"calls": len(rs), "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "by_mode": {}}
        for r in rs:
            out["prompt_tokens"] += r["prompt_tokens"]
            out["completion_tokens"] += r["completion_tokens"]
            out["cost_usd"] += r["cost_usd"]
            m = out["by_mode"].setdefault(r["mode"], {"calls": 0, "cost_usd": 0.0})
            m["calls"] += 1
            m["cost_usd"] = round(m["cost_usd"] + r["cost_usd"], 6)
        out["cost_usd"] = round(out["cost_usd"], 6)
        out["live_tokens_today"] = self.used_today("live")
        out["daily_token_cap"] = self.s.daily_token_cap
        return out
