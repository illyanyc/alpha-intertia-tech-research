"""The shipped lab config: tiers, families, vendors, and the static lab rules."""

import re
from pathlib import Path

import pytest

from labfakes import lab_routing
from research.lab.escalation import check_lab_routing
from research.models_client import Routing
from research.selfdev.guard import protected_kind
from research.spend import PriceTable

ROOT = Path(__file__).resolve().parents[1]


def test_shipped_tiers_match_the_routing_design():
    r = Routing.load()
    model = {role: route.model for role, route in r.agents.items()}
    assert model["pi"] == "claude-fable-5-2" and r.tiers["pi"].fallback == "claude-opus-5-5"
    assert model["solver"] == "claude-opus-5-5"
    assert model["formalizer"] == model["lean"] == "claude-sonnet-5-5"
    assert model["modeling"] == model["engineering"] == "moonshotai/Kimi-K3.1-Pro"
    assert r.tiers["postdoc_code"].fallback == "claude-sonnet-5-5"
    assert model["research"] == model["chat_digest"] == "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    assert r.tiers["undergrad"].fallback == "claude-haiku-5-5"
    assert model["validator_card"] == "moonshotai/Kimi-K3.1-Pro" and model["validator_work"] == "claude-sonnet-5-5"
    assert model["review"] == "claude-sonnet-5-5" and model["faculty_reader"] == "zai-org/GLM-5.3"
    assert r.lab.enabled and not r.lean_batch.enabled
    assert r.escalation.per_epoch == 1 and r.escalation.min_remaining_usd == 0.50
    assert r.lean_batch.hold_usd() == pytest.approx(0.8317, abs=1e-3)


def test_shipped_config_passes_the_lab_rules_and_has_prices():
    r = Routing.load()
    assert check_lab_routing(r) == []
    table = PriceTable.load()
    assert r.models() <= set(table.models)
    for role, route in r.agents.items():
        assert route.expected_output_tokens and route.expected_output_tokens <= route.max_tokens, role


def test_no_gemini_or_openai_anywhere():
    pattern = re.compile(r"\b(gemini|openai|gpt-\d|google-genai|GEMINI_API_KEY|OPENAI_API_KEY)\b", re.I)
    allowed = {  # files that say the vendors are excluded, or refuse their keys
        "src/research/review_worker.py", "src/research/lab/escalation.py", "src/research/models_client.py",
        "config/prices.toml", "config/models.toml", "tests/test_deploy.py", "tests/test_models_client.py",
        "tests/test_lab_config.py", "README.md", "docs/setup-guide.md",
    }
    offenders = []
    for path in [*ROOT.glob("src/**/*.py"), *ROOT.glob("config/*.toml"), *ROOT.glob("deploy/**/*.py"),
                 ROOT / "pyproject.toml", ROOT / ".env.example"]:
        rel = str(path.relative_to(ROOT))
        if rel not in allowed and pattern.search(path.read_text()):
            offenders.append(rel)
    assert offenders == []
    assert "openai" not in (ROOT / "uv.lock").read_text() and "google-genai" not in (ROOT / "uv.lock").read_text()


def test_changing_a_tier_model_needs_no_code():
    r = lab_routing(tiers={"validator_card": {"model": "glm"}})
    assert r.agents["validator_card"].model == "glm"
    assert r.agents["modeling"].model == "kimi"  # other tiers untouched


def test_agent_cannot_override_its_tier_model():
    with pytest.raises(ValueError, match="set the model on tier"):
        Routing.model_validate({"tiers": {"t": {"model": "a"}},
                                "agents": {"x": {"tier": "t", "model": "b", "max_tokens": 10}}})
    with pytest.raises(ValueError, match="unknown tier"):
        Routing.model_validate({"agents": {"x": {"tier": "nope", "max_tokens": 10}}})
    with pytest.raises(ValueError, match="cannot exceed"):
        Routing.model_validate({"agents": {"x": {"model": "a", "max_tokens": 10, "expected_output_tokens": 11}}})


def test_lab_rules_catch_bad_configs():
    assert check_lab_routing(lab_routing()) == []
    cross = lab_routing(tiers={"pi": {"model": "anth-fable", "fallback": "kimi"}})
    assert any("own family" in p for p in check_lab_routing(cross))
    authoring_reader = lab_routing(tiers={"faculty_reader": {"model": "kimi"}})
    assert any("authors nothing" in p for p in check_lab_routing(authoring_reader))
    no_family = Routing.model_validate({"agents": {"x": {"model": "mystery", "max_tokens": 10}}})
    assert any("no family" in p for p in check_lab_routing(no_family))
    vendor = Routing.model_validate({"families": {"gpt-6": "x"}, "agents": {"x": {"model": "gpt-6", "max_tokens": 1}}})
    assert any("no Gemini or OpenAI" in p for p in check_lab_routing(vendor))


@pytest.mark.parametrize("path", ["prompts/pi.md", "prompts/validator.md", "prompts/faculty.md",
                                  "src/research/lab/independence.py", "src/research/lab/escalation.py"])
def test_selfdev_bot_cannot_edit_the_lab_audit(path):
    assert protected_kind(path) == "protected_core"
