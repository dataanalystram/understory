import dataclasses
import json

import httpx
import pytest

from understory import fixtures
from understory.agent import SecondLook, build_messages
from understory.db import DB
from understory.inference import FixtureClient, InferenceError, NebiusClient
from understory.ledger import Ledger

KEY = "sk-test-not-a-real-key-123"
VERDICT = {
    "verdict": "real_clearing", "confidence": 0.9, "land_use_2020": "agroforestry", "ndvi_trend": "sharp_drop",
    "change_date": "2023", "cues": [{"label": "Bare soil", "kind": "clearing", "year": 2024, "box": [0.3, 0.3, 0.6, 0.6]}],
    "reasoning_summary": "NDVI fell from 0.74 to 0.49 with a hard-edged opening after 2020.", "evidence_needed": [],
}


def live_settings(settings):
    return dataclasses.replace(settings, api_key=KEY, mode="live", base_url="https://api.tokenfactory.nebius.com/v1/")


def completion(content="", tool_calls=None, usage=None):
    return {"id": "req-1", "choices": [{"message": {"content": content, "tool_calls": tool_calls}}],
            "usage": usage or {"prompt_tokens": 5000, "completion_tokens": 900, "prompt_tokens_details": {"cached_tokens": 4000}}}


def test_nebius_request_shape(settings):
    seen = {}

    def handler(req: httpx.Request):
        seen["url"] = str(req.url)
        seen["auth"] = req.headers["authorization"]
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json=completion(json.dumps(VERDICT)))

    c = NebiusClient(live_settings(settings), transport=httpx.MockTransport(handler))
    r = c.chat([{"role": "user", "content": "hi"}], response_format={"type": "json_object"}, temperature=0.6, seed=3)
    assert seen["url"] == "https://api.tokenfactory.nebius.com/v1/chat/completions"
    assert seen["auth"] == f"Bearer {KEY}"
    assert seen["body"]["model"] == "nvidia/Nemotron-3.5-Super-VL"
    assert seen["body"]["response_format"] == {"type": "json_object"}
    # cookbook: no sampling fields are sent for this model unless SEND_SAMPLING=1
    assert "seed" not in seen["body"] and "temperature" not in seen["body"]
    assert (r.prompt_tokens, r.completion_tokens, r.cached_tokens, r.mode) == (5000, 900, 4000, "live")


def test_retries_then_errors_without_leaking_key(settings, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_: None)
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(429, headers={"retry-after": "0"}) if calls["n"] < 3 else httpx.Response(401, text="bad key")

    c = NebiusClient(live_settings(settings), transport=httpx.MockTransport(handler))
    with pytest.raises(InferenceError) as e:
        c.chat([{"role": "user", "content": "x"}])
    assert calls["n"] == 3 and KEY not in str(e.value) and "401" in str(e.value)


def test_requires_key(settings):
    with pytest.raises(InferenceError):
        NebiusClient(settings)


def test_fixture_client_is_labelled(settings):
    c = FixtureClient(settings, fixtures.synthesise)
    plot = {"id": "X-1", "layers": {"loss_post2020_pct": 0, "loss_years": []},
            "series": [{"year": y, "ndvi_mean": 0.8, "cloud_frac": 0} for y in (2019, 2020, 2022, 2024, 2026)],
            "chip": {"polygon": [[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]]}}
    r = c.chat([], fixture={"purpose": "second_look", "plot": plot, "sample": 0, "commodity": "coffee"})
    assert r.mode == "fixture" and json.loads(r.text)["verdict"] == "likely_false_positive"
    with pytest.raises(InferenceError):
        c.chat([])


def test_agent_tool_loop_and_ledger(settings, seeded):
    plot = seeded.plot("HN-002")
    ship = seeded.db.get("shipments", "id", "hn-coffee-2027-01")
    replies = [
        completion("", tool_calls=[{"id": "t1", "type": "function", "function": {"name": "get_chip", "arguments": '{"year": 2022, "layer": "ndvi"}'}}]),
        completion(json.dumps(VERDICT)),
        completion(json.dumps(VERDICT | {"confidence": 0.8})),
    ]
    bodies = []

    def handler(req):
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json=replies[len(bodies) - 1])

    s = live_settings(settings)
    client = NebiusClient(s, transport=httpx.MockTransport(handler))
    led = Ledger(DB(":memory:"), s)
    out = SecondLook(client, led, samples=2).run(plot, ship, seeded.chip_dir("HN-002"))
    assert out["final"] == "real_clearing" and out["confidence"] == 0.8 and out["mode"] == "live"
    assert len(bodies) == 3
    # the tool answer carried the requested NDVI chip as an image in a user turn
    assert bodies[1]["messages"][-1]["content"][1]["type"] == "image_url"
    assert led.summary()["calls"] == 3
    # first call sends the system prompt, 5 RGB + 2 NDVI chips and the structured-output schema
    imgs = [c for c in bodies[0]["messages"][1]["content"] if c["type"] == "image_url"]
    assert len(imgs) == 7 and bodies[0]["response_format"]["type"] == "json_schema"


def test_prompt_mentions_cutoff_and_never_compliant(seeded):
    ship = seeded.db.get("shipments", "id", "hn-coffee-2027-01")
    msgs = build_messages(seeded.plot("HN-001"), ship, seeded.chip_dir("HN-001"))
    assert "31 December 2020" in msgs[0]["content"] and "Never state" in msgs[0]["content"]
    assert "HN-001" in msgs[1]["content"][0]["text"]


def test_schema_400_falls_back_to_json_object(settings):
    bodies = []

    def handler(req):
        b = json.loads(req.content)
        bodies.append(b)
        if b["response_format"]["type"] == "json_schema":
            assert b["response_format"]["json_schema"]["strict"] is True
            return httpx.Response(400, json={"error": "response_format json_schema not supported"})
        return httpx.Response(200, json=completion("<think>looking at chips {not json}</think>" + json.dumps(VERDICT)))

    c = NebiusClient(live_settings(settings), transport=httpx.MockTransport(handler))
    r = c.chat([{"role": "user", "content": "x"}],
               response_format={"type": "json_schema", "json_schema": {"name": "verdict", "schema": {}}})
    assert [b["response_format"]["type"] for b in bodies] == ["json_schema", "json_object"]
    from understory.verdict import parse

    assert parse(r.text).verdict.value == "real_clearing"


def test_network_failure_is_reported(settings, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_: None)

    def handler(req):
        raise httpx.ConnectError("down")

    c = NebiusClient(live_settings(settings), transport=httpx.MockTransport(handler))
    with pytest.raises(InferenceError) as e:
        c.chat([{"role": "user", "content": "x"}])
    assert "network error" in str(e.value) and KEY not in str(e.value)


def test_schema_400_falls_back_to_json_object(settings):
    bodies = []

    def handler(req):
        b = json.loads(req.content)
        bodies.append(b)
        if b["response_format"]["type"] == "json_schema":
            assert b["response_format"]["json_schema"]["strict"] is True
            return httpx.Response(400, json={"error": "response_format json_schema not supported"})
        return httpx.Response(200, json=completion("<think>looking at chips {not json}</think>" + json.dumps(VERDICT)))

    c = NebiusClient(live_settings(settings), transport=httpx.MockTransport(handler))
    r = c.chat([{"role": "user", "content": "x"}],
               response_format={"type": "json_schema", "json_schema": {"name": "verdict", "schema": {}}})
    assert [b["response_format"]["type"] for b in bodies] == ["json_schema", "json_object"]
    from understory.verdict import parse

    assert parse(r.text).verdict.value == "real_clearing"


def test_network_failure_is_reported(settings, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_: None)

    def handler(req):
        raise httpx.ConnectError("down")

    c = NebiusClient(live_settings(settings), transport=httpx.MockTransport(handler))
    with pytest.raises(InferenceError) as e:
        c.chat([{"role": "user", "content": "x"}])
    assert "network error" in str(e.value) and KEY not in str(e.value)
