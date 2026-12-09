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
