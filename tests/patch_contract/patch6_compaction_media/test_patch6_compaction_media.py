"""Contract tests — patch 6: fix: preserve inline media data URLs during compaction redaction.

Behavior under contract:
* Binary media data URLs (``data:image/*``, ``data:audio/*``, ``data:video/*``)
  survive ``_redact_compaction_text`` intact even when their base64 payload
  resembles a JWT (``eyJ...``) or API key, while surrounding secrets are still
  redacted;
* >= 11 inline media data URLs in a single payload survive without placeholder
  prefix collision (index 1 must not corrupt index 10/11);
* Non-media data URLs (e.g. ``data:text/plain;base64,...``) do NOT bypass
  strict compaction secret redaction.
"""

from __future__ import annotations

import json

SECRET = "sk-proj-TestSecretTokenValue1234567890ABCDEF"
OAUTH_URL = "https://accounts.example.test/callback?code=auth_secret_code_999&state=xyz"


def test_inline_image_data_url_survives_compaction_redaction():
    """JWT-shaped base64 image data URL survives while adjacent secrets are redacted."""
    from agent.context_compressor import _redact_compaction_text

    image_url = "data:image/png;base64,eyJabcdefghij+AB"
    history = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"token {SECRET} url {OAUTH_URL}"},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        }
    ]

    redacted = _redact_compaction_text(json.dumps(history))

    assert image_url in redacted
    assert SECRET not in redacted
    assert "auth_secret_code_999" not in redacted


def test_redact_compaction_text_preserves_twelve_inline_images_without_prefix_collision():
    """Index 1 placeholder must not collide with index 10/11 when >= 11 images appear."""
    from agent.context_compressor import _redact_compaction_text

    urls = [f"data:image/png;base64,img{i:02d}AAAA{SECRET}" for i in range(12)]
    raw = " ".join(urls) + f" plain={SECRET}"
    out = _redact_compaction_text(raw)

    for url in urls:
        assert url in out, f"missing or corrupted data URL: {url}"
    assert f"plain={SECRET}" not in out


def test_redact_compaction_text_still_redacts_non_media_data_urls():
    """Only binary media (image/audio/video) data URLs bypass redaction; data:text/plain must not."""
    from agent.context_compressor import _redact_compaction_text

    text_url = f"data:text/plain;base64,token={SECRET}"
    image_url = f"data:image/png;base64,token={SECRET}"
    assert SECRET not in _redact_compaction_text(text_url)
    assert image_url in _redact_compaction_text(image_url)
