"""Contract tests — patch 3: model-agnostic local probe for the reasoning_content
echo-back contract (agent/message_sanitization.py + agent/reasoning_params.py).

Behavior under contract:
* The probe asks the ROUTE, never a model name: it replays an assistant tool-call
  turn carrying no ``reasoning_content`` and reads a 400/422 that an echo fixes as
  the echo-back contract. Repointing a router alias at a brand-new model therefore
  needs no code change;
* local endpoints only (loopback/LAN/.ts.net); remote URLs generate no traffic;
* answers cache per ``(base_url, model)`` for ``_REASONING_PROBE_TTL_S``; an
  inconclusive probe (down, unauthorised, or a rejection the echo does not fix)
  answers False and retries after ``_REASONING_PROBE_RETRY_S`` so a router hiccup
  never pins detection off and a model hot-swap self-heals without a restart;
* ``stale_thinking_reaches_wire`` and ``ReasoningParamsMixin``
  (``_needs_thinking_reasoning_pad`` / ``_needs_{mimo,kimi,deepseek}_tool_reasoning``)
  fall back to the probe when the rule table misses an alias route, and the pad and
  wire predicates never disagree.

Integration boundary: real urllib requests against a loopback router stub serving
``/v1/chat/completions``.
"""

from __future__ import annotations

import json


def _echo_router(*, enforce: bool = True, fail: bool = False):
    """Stub router: 400s a tool-call turn with no ``reasoning_content`` when enforcing."""
    def router(req):
        path = req.path.rstrip("/")
        if req.method != "POST" or not path.endswith("/chat/completions"):
            return 404, "application/json", json.dumps({"error": "not found"})
        if fail:
            return 500, "application/json", json.dumps({"error": "boom"})
        messages = (req.json or {}).get("messages") or []
        assistant = next((m for m in messages if m.get("role") == "assistant"), {})
        if enforce and not assistant.get("reasoning_content"):
            return 400, "application/json", json.dumps(
                {"error": {"message": "Missing `reasoning_content` field in the assistant message"}})
        return 200, "application/json", json.dumps(
            {"choices": [{"message": {"role": "assistant", "content": "OK"}}]})
    return router


# ── Integration: the route answers, the model name is never consulted ────────

def test_echo_enforcing_route_is_detected(stub_http_server):
    """A backend that 400s an un-echoed tool-call turn is flagged — under ANY model id."""
    from agent import message_sanitization as ms

    svc = stub_http_server(_echo_router(enforce=True))
    url = svc.base_url.rstrip("/") + "/v1"

    assert ms.probe_reasoning_echo_required(url, model="fast") is True
    # A name nobody has heard of, on the same route: same answer, no table entry needed.
    assert ms.probe_reasoning_echo_required(url, model="ling-3.3-flash") is True
    # Two requests per model: the rejected turn, then the identical turn carrying an echo.
    posts = [r for r in svc.requests if r.path.endswith("/chat/completions")]
    assert len(posts) == 4, "cached per model, so one A/B pair each"
    echoes = [bool((r.json or {}).get("messages", [{}, {}])[1].get("reasoning_content")) for r in posts]
    assert echoes == [False, True, False, True], "probe must A/B the echo, not just record a 400"


def test_route_without_echo_contract_is_not_flagged(stub_http_server):
    """A backend that answers a tool-call turn with no echo needs no padding."""
    from agent import message_sanitization as ms

    svc = stub_http_server(_echo_router(enforce=False))
    url = svc.base_url.rstrip("/") + "/v1"

    assert ms.probe_reasoning_echo_required(url, model="smart") is False
    assert len(svc.requests) == 1, "an accepted probe must not send the echo variant"


def test_rejection_the_echo_does_not_fix_is_not_the_contract(stub_http_server):
    """A 400 that an echo does not fix (bad schema, bad auth, ...) is not echo-back."""
    from agent import message_sanitization as ms

    def always_400(req):
        return 400, "application/json", json.dumps({"error": {"message": "unsupported parameter: tools"}})

    svc = stub_http_server(always_400)
    url = svc.base_url.rstrip("/") + "/v1"

    assert ms.probe_reasoning_echo_required(url, model="fast") is False


def test_non_local_endpoint_is_never_probed():
    """Remote endpoints return False and generate no traffic."""
    from agent import message_sanitization as ms

    calls = []
    transport = lambda *a, **kw: calls.append(a)

    for remote in ("https://api.openai.com/v1", "https://openrouter.ai/api/v1",
                   "http://example.com:8000/v1"):
        assert ms.probe_reasoning_echo_required(remote, model="fast", _urlopen=transport) is False

    assert calls == [], "remote URLs must never reach the transport"


def test_result_is_cached_per_route_and_model(stub_http_server):
    """Confirmed answers serve from cache, keyed per (base_url, model)."""
    from agent import message_sanitization as ms

    svc = stub_http_server(_echo_router(enforce=True))
    url = svc.base_url.rstrip("/") + "/v1"

    assert ms.probe_reasoning_echo_required(url, model="fast") is True
    hits = len(svc.requests)
    assert ms.probe_reasoning_echo_required(url, model="fast") is True
    assert len(svc.requests) == hits, "cached probe re-hit the endpoint"

    # A different alias on the same router is a different key (and its own answer).
    svc.server.router = _echo_router(enforce=False)
    assert ms.probe_reasoning_echo_required(url, model="smart") is False
    assert len(svc.requests) > hits


def test_failed_probe_retries_after_cooldown(stub_http_server, monkeypatch):
    """An unreachable router must not pin detection off: after the cooldown the
    probe re-runs and picks the route back up."""
    from agent import message_sanitization as ms

    import time
    clock = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: clock)
    svc = stub_http_server(_echo_router(enforce=True, fail=True))
    url = svc.base_url.rstrip("/") + "/v1"

    assert ms.probe_reasoning_echo_required(url, model="fast") is False

    svc.server.router = _echo_router(enforce=True)  # endpoint back up
    clock += ms._REASONING_PROBE_RETRY_S + 1.0
    assert ms.probe_reasoning_echo_required(url, model="fast") is True, "failed probe pinned detection off"


def test_model_hotswap_self_heals_after_ttl(stub_http_server, monkeypatch):
    """Repointing an alias at a model with a different echo contract is picked up
    after the TTL — no gateway restart, no code change."""
    from agent import message_sanitization as ms

    import time
    clock = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: clock)
    svc = stub_http_server(_echo_router(enforce=True))
    url = svc.base_url.rstrip("/") + "/v1"

    assert ms.probe_reasoning_echo_required(url, model="smart") is True

    # smart: NemoChonk -> Ling-3.3-Flash (a model that does NOT enforce the echo).
    svc.server.router = _echo_router(enforce=False)
    clock += ms._REASONING_PROBE_TTL_S + 1.0
    assert ms.probe_reasoning_echo_required(url, model="smart") is False


# ── Integration: the pad/wire predicates key off the probe ──────────────────

def test_stale_thinking_reaches_wire_falls_back_to_probe(stub_http_server):
    """On an alias route the rule table misses (model "fast"), the wire-truth
    predicate answers via the probe; the table alone still says no."""
    from agent import message_sanitization as ms

    svc = stub_http_server(_echo_router(enforce=True))
    url = svc.base_url.rstrip("/") + "/v1"

    assert ms.stale_thinking_reaches_wire("chat_completions", "custom", "fast", url) is True
    # No api_mode (bare compressor) branch falls back to the probe too.
    assert ms.stale_thinking_reaches_wire(None, "custom", "fast", url) is True
    # The rule TABLE still misses the alias; only the probe knows better, so the
    # echo-suppression predicate and the wire-truth predicate must not disagree.
    assert ms.needs_reasoning_echo("custom", "fast", url) is False


def test_mixin_pad_and_family_predicates_share_the_probe(stub_http_server):
    """ReasoningParamsMixin: pad fallback + the per-family predicates resolve
    through the one probe answer on alias routes."""
    from agent.reasoning_params import ReasoningParamsMixin

    class FakeAgent(ReasoningParamsMixin):
        pass

    svc = stub_http_server(_echo_router(enforce=True))
    url = svc.base_url.rstrip("/") + "/v1"

    agent = FakeAgent()
    agent.provider = "custom"
    agent.model = "fast"  # defeats every rule-table substring
    agent.base_url = url
    agent.api_mode = "chat_completions"
    agent.session_id = None

    assert agent._needs_thinking_reasoning_pad() is True
    assert agent._probe_local_requires_reasoning_echo() is True
    assert agent._needs_mimo_tool_reasoning() is True
    assert agent._needs_kimi_tool_reasoning() is True
    assert agent._needs_deepseek_tool_reasoning() is True


def test_multi_model_router_does_not_cross_contaminate_aliases(stub_http_server):
    """A router where fast enforces the echo and smart does not: smart must NOT
    inherit fast's padding (nor the reverse)."""
    from agent import message_sanitization as ms
    from agent.reasoning_params import ReasoningParamsMixin

    class FakeAgent(ReasoningParamsMixin):
        pass

    def router(req):
        return _echo_router(enforce=((req.json or {}).get("model") == "fast"))(req)

    svc = stub_http_server(router)
    url = svc.base_url.rstrip("/") + "/v1"

    def agent_for(model):
        agent = FakeAgent()
        agent.provider = "custom"
        agent.model = model
        agent.base_url = url
        agent.api_mode = "chat_completions"
        agent.session_id = None
        return agent

    fast_agent, smart_agent = agent_for("fast"), agent_for("smart")
    assert fast_agent._needs_deepseek_tool_reasoning() is True
    assert fast_agent._needs_thinking_reasoning_pad() is True
    assert smart_agent._needs_deepseek_tool_reasoning() is False
    assert smart_agent._needs_thinking_reasoning_pad() is False
    assert ms.stale_thinking_reaches_wire(None, "custom", "fast", url) is True
    assert ms.stale_thinking_reaches_wire(None, "custom", "smart", url) is False
