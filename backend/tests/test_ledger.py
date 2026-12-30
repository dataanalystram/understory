import dataclasses

import pytest

from understory.db import DB
from understory.ledger import CapExceeded, Ledger, cost_usd


def test_cost_maths(settings):
    assert cost_usd(settings, 1_000_000, 0) == pytest.approx(0.30)
    assert cost_usd(settings, 0, 1_000_000) == pytest.approx(0.90)
    # 800k cached of 1M prompt: 200k*0.30 + 800k*0.06 per M
    assert cost_usd(settings, 1_000_000, 0, cached_tokens=800_000) == pytest.approx(0.06 + 0.048)
    assert cost_usd(settings, 100, 0, cached_tokens=500) == pytest.approx(100 * 0.06 / 1e6)
    with pytest.raises(ValueError):
        cost_usd(settings, -1, 0)


def test_cap_applies_to_live_only(settings):
    s = dataclasses.replace(settings, daily_token_cap=10_000)
    led = Ledger(DB(":memory:"), s)
    led.record(plot_id="A", purpose="second_look", mode="live", prompt_tokens=6000, completion_tokens=1000)
    led.record(plot_id="A", purpose="second_look", mode="fixture", prompt_tokens=90_000, completion_tokens=1000)
    assert led.used_today("live") == 7000
    led.check(2000, "live")
    with pytest.raises(CapExceeded):
        led.check(5000, "live")
    led.check(10**9, "fixture")  # fixtures cost nothing
    summ = led.summary(["A"])
    assert summ["calls"] == 2 and set(summ["by_mode"]) == {"live", "fixture"}
    assert summ["cost_usd"] == pytest.approx(cost_usd(s, 96_000, 2000))
