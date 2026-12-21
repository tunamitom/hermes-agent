"""Startup network.env precedence, quote stripping, and profile secret-scope filtering."""
from __future__ import annotations

import os
from pathlib import Path

import hermes_constants


def test_network_env_import_precedence_and_quotes(hermes_home, monkeypatch):
    profile = hermes_home / "profiles" / "secondary"
    profile.mkdir(parents=True)
    shared = hermes_home / ".hermes"
    shared.mkdir()
    (shared / "network.env").write_text(
        "# comment\n\n"
        "PATCH_SHARED=shared\n"
        "PATCH_PROFILE=shared\n"
        "PATCH_EXPLICIT=shared\n"
        'PATCH_QUOTED="turin.tail0a4b4e.ts.net"\n'
        "invalid\n",
        encoding="utf-8",
    )
    (profile / "network.env").write_text(
        "PATCH_PROFILE=profile\nPATCH_EXPLICIT=profile\n",
        encoding="utf-8",
    )
    for k in ("PATCH_SHARED", "PATCH_PROFILE", "PATCH_EXPLICIT", "PATCH_QUOTED"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PATCH_EXPLICIT", "process")
    monkeypatch.setenv("HERMES_HOME", str(profile))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: hermes_home))
    prev_values = dict(hermes_constants._NETWORK_ENV_VALUES)
    home_tok = hermes_constants.set_hermes_home_override(str(profile))
    try:
        hermes_constants._load_network_env()
        assert os.getenv("PATCH_SHARED") == "shared"
        assert os.getenv("PATCH_PROFILE") == "profile"
        assert os.getenv("PATCH_EXPLICIT") == "process"
        assert os.getenv("PATCH_QUOTED") == "turin.tail0a4b4e.ts.net"
    finally:
        hermes_constants.reset_hermes_home_override(home_tok)
        hermes_constants._NETWORK_ENV_VALUES = prev_values


def test_network_env_resolves_topology_but_blocks_secrets_in_routed_profile_scope(
    hermes_home, monkeypatch
):
    """A served profile's scope sees non-secret topology vars (e.g. TURIN_HOST) from
    network.env, while credential-named keys (API_SERVER_KEY, *_TOKEN, *_SECRET) stay
    blocked across profile boundaries."""
    from agent.secret_scope import (
        build_profile_secret_scope,
        get_secret,
        reset_secret_scope,
        serves_routed_profile,
        set_secret_scope,
    )

    profile = hermes_home / "profiles" / "secondary"
    profile.mkdir(parents=True)
    shared = hermes_home / ".hermes"
    shared.mkdir()
    (shared / "network.env").write_text(
        "PATCH_SCOPE_HOST=router.example\n"
        "API_SERVER_KEY=super-secret-machine-key\n"
        "GATEWAY_API_KEY=another-secret\n"
        "CUSTOM_TOKEN=tok-123\n",
        encoding="utf-8",
    )
    for k in ("PATCH_SCOPE_HOST", "API_SERVER_KEY", "GATEWAY_API_KEY", "CUSTOM_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: hermes_home))

    prev_values = dict(hermes_constants._NETWORK_ENV_VALUES)
    token = None
    try:
        hermes_constants._load_network_env()
        token = set_secret_scope(build_profile_secret_scope(profile), profile_home=profile)
        assert serves_routed_profile() is True
        assert get_secret("PATCH_SCOPE_HOST") == "router.example"
        assert get_secret("PATCH_SCOPE_ABSENT") is None
        assert get_secret("API_SERVER_KEY") is None
        assert get_secret("GATEWAY_API_KEY") is None
        assert get_secret("CUSTOM_TOKEN") is None
    finally:
        if token is not None:
            reset_secret_scope(token)
        hermes_constants._NETWORK_ENV_VALUES = prev_values
