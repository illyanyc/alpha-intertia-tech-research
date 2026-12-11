"""A card referee is told exactly which targets a card review allows (epoch 20261211T212854Z-a26006: the message
listed "notebook, or path" for a card review, the model kept targeting them, and the epoch errored)."""

import pytest

from research.lab.agents import check_reply
from research.models import Objection, RefereeReply


def reply(target: str) -> RefereeReply:
    return RefereeReply(verdict="major", summary="s", objections=[Objection(target=target, text="t")])


def test_a_card_review_names_only_card_targets():
    with pytest.raises(ValueError) as exc:
        check_reply(reply("path"), {"a#1"}, steps=7)
    msg = str(exc.value)
    assert "step:N (N < 7), a hit id from the evidence pack" in msg and "no notebook or product path" in msg
    assert "notebook, or path" not in msg


def test_a_work_review_still_allows_notebook_and_path():
    check_reply(reply("notebook"), {"a#1", "notebook", "path"}, steps=3)
    with pytest.raises(ValueError, match="notebook, path: \\['step:5'\\]"):
        check_reply(reply("step:5"), {"a#1", "notebook", "path"}, steps=3)
