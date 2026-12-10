from datetime import UTC, datetime, timedelta

import pytest

from research.models import Budget, EvidencePack, Hit, Lesson
from research.prompting import (
    PromptBudgetExceeded,
    PromptContext,
    PromptLibrary,
    assemble,
    assemble_within,
    messages_within,
    trim_pack,
)


def hit(i: int) -> Hit:
    return Hit(id=f"k#{i}", corpus="negative-energy", modality="chunk", score=1.0, title="t", citation="c",
               locator="p. 1", quote=f"quote {i}")


def lesson(text: str) -> Lesson:
    now = datetime.now(UTC)
    return Lesson(epoch_id="e1", corpus="negative-energy", text=text, prompt_version=1, created_at=now,
                  expires_at=now + timedelta(days=1))


BUDGET = Budget(epoch_usd_cap=5, day_usd_cap=20, month_usd_cap=100, epoch_usd_reserved=0.5, epoch_usd_spent=1.0,
                epochs_today=1, epochs_per_day_cap=4)


def pack(n_support=2, n_context=3) -> EvidencePack:
    return EvidencePack(corpus="negative-energy", phenomenon="p", support=[hit(i) for i in range(n_support)],
                        contradict=[], context=[hit(100 + i) for i in range(n_context)], gaps=[])


def test_header_then_template_then_sections_in_order():
    ctx = PromptContext(corpus="negative-energy", namespace="negative-energy", phenomenon="Casimir pressure",
                        budget=BUDGET, scratch=pack(), lessons=[lesson("use 'quantum inequality'")],
                        prior_failures=["epoch x: refused"])
    text = assemble("solver", ctx)
    lib = PromptLibrary()
    order = [lib.header[:30], "You are the solver", "Corpus: negative-energy. Namespace: negative-energy.",
             "Casimir pressure", "Epoch spent $1.50 of $5.00", "Previous stage (EvidencePack)",
             "These are hints, not evidence", "Prior epoch failures"]
    positions = [text.index(s) for s in order]
    assert positions == sorted(positions)


def test_missing_lesson_section_is_omitted():
    text = assemble("solver", PromptContext(corpus="quantum", phenomenon="p"))
    assert "Lessons from earlier epochs" not in text
    assert "Prior epoch failures" not in text
    assert "Epoch spent" not in text


def test_research_agent_never_gets_hits_or_scratch():
    ctx = PromptContext(corpus="quantum", phenomenon="p", scratch=pack(), hits=[hit(1)])
    text = assemble("research", ctx)
    assert "quote 1" not in text and "Previous stage" not in text


def test_pack_trim_keeps_support_first():
    trimmed = trim_pack(pack(n_support=10, n_context=10), limit=12)
    assert len(trimmed.support) == 10 and len(trimmed.context) == 2


def test_solver_sees_every_hit_of_a_grid_sized_pack():
    """Epoch 22fe72 refused because the solver saw 12 of 61 pack hits: the case, damping, harmonic and
    storage chunks were in the pack but cut from the prompt."""
    big = pack(n_support=26, n_context=35)
    text = assemble("solver", PromptContext(corpus="negative-energy", phenomenon="p", scratch=big))
    for h in big.support + big.context:
        assert f'"{h.id}"' in text


def test_budget_drops_lessons_then_context_never_support():
    ctx = PromptContext(corpus="negative-energy", phenomenon="p", scratch=pack(),
                        lessons=[lesson("L" * 2000)])
    full = assemble("solver", ctx)
    no_lessons = assemble_within("solver", ctx, lambda s: len(s) < len(full) - 1000)
    assert "LLLL" not in no_lessons and "quote 100" in no_lessons

    limit = len(no_lessons) - 50
    lean = assemble_within("solver", ctx, lambda s: len(s) < limit)
    assert "quote 100" not in lean and "quote 0" in lean and "quote 1" in lean

    with pytest.raises(PromptBudgetExceeded):
        assemble_within("solver", ctx, lambda s: False)


def test_messages_split_system_and_user():
    system, user = messages_within("solver", PromptContext(corpus="quantum", phenomenon="p"), lambda s: True)
    assert system.startswith(PromptLibrary().header) and "You are the solver" in system
    assert user.startswith("Corpus: quantum")


def test_header_and_version():
    lib = PromptLibrary()
    assert lib.version >= 1
    assert "Do not invent citations" in lib.header
