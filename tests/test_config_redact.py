import logging
import os

import pytest

from research import redact
from research.config import Settings, parse_model_urls


def test_secrets_are_popped_from_environment(monkeypatch):
    monkeypatch.setenv("TURBOPUFFER_API_KEY", "tpuf_fake_value_1234567890")
    monkeypatch.setenv("RESEARCH_API_TOKEN", "dashboard-token-123456")
    monkeypatch.setenv("TURBOPUFFER_REGION", "aws-us-east-1")
    s = Settings.from_env()
    assert "TURBOPUFFER_API_KEY" not in os.environ
    assert "RESEARCH_API_TOKEN" not in os.environ
    assert s.turbopuffer_region == "aws-us-east-1"
    assert s.turbopuffer_api_key.get_secret_value() == "tpuf_fake_value_1234567890"
    assert "tpuf_fake" not in repr(s)
    assert set(s.secret_values()) == {"tpuf_fake_value_1234567890", "dashboard-token-123456"}


def test_redact_exact_values_and_shapes():
    text = "key=sk-ant-abcdefghijklmnop and mine=hunter2hunter2 auth Bearer abcdefghijklmnop"
    out = redact.redact(text, ["hunter2hunter2"])
    assert "sk-ant-abc" not in out
    assert "hunter2" not in out
    assert "Bearer [REDACTED]" in out


def test_logging_filter(caplog):
    logger = logging.getLogger("t")
    logger.addFilter(redact.RedactingFilter(["s3cr3tvalue"]))
    with caplog.at_level(logging.INFO):
        logger.info("calling with %s", "s3cr3tvalue")
    assert "s3cr3tvalue" not in caplog.text
    assert "[REDACTED]" in caplog.text


def test_modal_tokens_are_optional_secrets(monkeypatch):
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    assert Settings.from_env().modal_token_id is None
    fake = "placeholder" * 2
    monkeypatch.setenv("MODAL_TOKEN_ID", fake + "id")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", fake)
    s = Settings.from_env()
    assert "MODAL_TOKEN_SECRET" not in os.environ
    assert fake in s.secret_values()
    assert s.provider_keys() == {"anthropic": None, "modal": None}  # workspace tokens are not model keys


def test_modal_proxy_token_is_a_popped_secret_and_urls_are_per_model(monkeypatch):
    fake_id, fake_secret = "wk-" + "placeholder" * 2, "ws-" + "placeholder" * 2
    monkeypatch.setenv("MODAL_PROXY_TOKEN_ID", fake_id)
    monkeypatch.setenv("MODAL_PROXY_TOKEN_SECRET", fake_secret)
    monkeypatch.setenv("MODAL_MODEL_API_URLS",
                       "moonshotai/Kimi-K3.1-Pro=https://kimi.example.invalid, zai-org/GLM-5.3=https://glm.example.invalid")
    s = Settings.from_env()
    assert "MODAL_PROXY_TOKEN_SECRET" not in os.environ and "MODAL_PROXY_TOKEN_ID" not in os.environ
    assert s.provider_keys()["modal"] == f"{fake_id}.{fake_secret}" and fake_secret in s.secret_values()
    assert s.modal_model_api_urls == {"moonshotai/Kimi-K3.1-Pro": "https://kimi.example.invalid",
                                      "zai-org/GLM-5.3": "https://glm.example.invalid"}


def test_bad_model_url_list_is_refused():
    with pytest.raises(ValueError):
        parse_model_urls("moonshotai/Kimi-K3.1-Pro")
    with pytest.raises(ValueError):
        parse_model_urls("m=http://plain.invalid")
    assert parse_model_urls("") == {}
