import logging
import os

from research import redact
from research.config import Settings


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


def test_modal_model_api_key_is_a_popped_secret(monkeypatch):
    fake = "placeholder" * 3
    monkeypatch.setenv("MODAL_API_KEY", fake)
    monkeypatch.setenv("MODAL_MODEL_API_URL", "https://example.invalid/v1")
    s = Settings.from_env()
    assert "MODAL_API_KEY" not in os.environ
    assert s.provider_keys()["modal"] == fake and fake in s.secret_values()
    assert s.modal_model_api_url == "https://example.invalid/v1"
