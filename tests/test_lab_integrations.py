"""Lab wiring at the edges: the Modal provider, the reviewer proxy and faculty file, the faculty room,
and the Leanstral batch. Every HTTP call goes to a MockTransport; nothing touches the network."""

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from agentfakes import ScriptedProvider, caps, seeded_store
from chatfakes import PASS, RoomProvider, say
from labfakes import lab_prices, lab_routing
from research import models_client
from research.api import create_app
from research.chat.handoffs import describe
from research.checks import CheckResult
from research.config import Settings
from research.epoch import EpochRecord, EpochSpec, LocalRecordSink, build_manifest
from research.lab.lean_batch import LeanBatchQueue, LeanJob, LeanProofResult, compile_proofs, run_nightly
from research.lab.settings import LeanBatchSettings
from research.models import (
    Agenda,
    EpochDecision,
    LabRecord,
    MechanismCard,
    Objection,
    RefereeReport,
    utcnow,
)
from research.models_client import MODAL_TIMEOUT, ModalModelProvider, build_providers, chat_completions_url
from research.review_worker import review_once
from research.runtime import build_runtime
from research.sandbox import JobResult, RunOutput
from research.spend import SpendLedger
from test_dashboard import wait_for

TOKEN = "lab-token-1234567"
H = {"Authorization": f"Bearer {TOKEN}"}
PHEN = "Quantum computer time travel"
STATEMENT = "theorem two_add_two : (2 : ℕ) + 2 = 4"


async def test_modal_provider_speaks_chat_completions_over_httpx():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"ok": true}', "reasoning_content": "step by step"}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 30},
        })

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = ModalModelProvider("wk-test.ws-test", {"moonshotai/Kimi-K3.1-Pro": "https://kimi.example.invalid/"},
                                  client=client)
    reply = await provider.complete(model="moonshotai/Kimi-K3.1-Pro", system="sys", user="hi", max_tokens=777)
    assert seen["url"] == "https://kimi.example.invalid/v1/chat/completions"
    assert seen["auth"] == "Bearer wk-test.ws-test"  # Proxy Token id.secret
    assert seen["body"] == {"model": "moonshotai/Kimi-K3.1-Pro", "max_tokens": 777, "stream": True,
                            "stream_options": {"include_usage": True},
                            "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]}
    assert reply.text == '{"ok": true}' and reply.input_tokens == 120 and reply.output_tokens == 30
    assert reply.reasoning_kind == "raw"


async def test_modal_provider_refuses_a_model_without_a_url():
    provider = ModalModelProvider("wk.ws", {}, client=httpx.AsyncClient(transport=httpx.MockTransport(
        lambda r: httpx.Response(500))))
    with pytest.raises(RuntimeError, match="MODAL_MODEL_API_URLS"):
        await provider.complete(model="zai-org/GLM-5.3", system="s", user="u", max_tokens=1)


async def test_modal_provider_retries_a_read_timeout_and_a_503_before_failing():
    """Re-certification epoch 042b71 ended in `ReadTimeout` at the notebook stage: one timed-out Modal reply
    failed the whole epoch, and the client's 600 s read timeout was shorter than a long reasoning reply."""
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1 or calls.get("always"):
            raise httpx.ReadTimeout("timed out", request=request)
        if calls["n"] == 2:
            return httpx.Response(503)
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    provider = ModalModelProvider("wk.ws", {"m": "https://m.example.invalid"}, retry_delays_s=(0, 0),
                                  client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    reply = await provider.complete(model="m", system="s", user="u", max_tokens=10)
    assert reply.text == "{}" and calls["n"] == 3

    calls["always"] = 1  # every attempt times out: the last error is raised
    with pytest.raises(httpx.ReadTimeout):
        await provider.complete(model="m", system="s", user="u", max_tokens=10)
    assert MODAL_TIMEOUT.read >= 1800


def sse(*chunks, done=True):
    lines = [f"data: {json.dumps(c)}" for c in chunks] + (["data: [DONE]"] if done else [])
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content="\n\n".join(lines) + "\n\n")


async def test_modal_provider_reads_a_streamed_reply():
    def handler(request):
        return sse({"choices": [{"delta": {"reasoning_content": "think "}}]},
                   {"choices": [{"delta": {"content": '{"ok"'}}]},
                   {"choices": [{"delta": {"content": ": true}"}, "finish_reason": "stop"}]},
                   {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 7,
                                             "completion_tokens_details": {"reasoning_tokens": 2}}})

    provider = ModalModelProvider("wk.ws", {"m": "https://m.example.invalid"},
                                  client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    reply = await provider.complete(model="m", system="s", user="u", max_tokens=10)
    assert (reply.text, reply.reasoning, reply.stop_reason) == ('{"ok": true}', "think ", "stop")
    assert (reply.input_tokens, reply.output_tokens, reply.reasoning_tokens) == (12, 7, 2)


async def test_a_modal_stream_that_goes_silent_is_retried(monkeypatch):
    """11 Dec 2026, epoch 816659: one Kimi solver call hung twice for the full 30-minute read timeout."""
    monkeypatch.setattr(models_client, "MODAL_IDLE_S", 0.05)
    calls = {"n": 0}

    class Stall(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices": [{"delta": {"content": "par"}}]}\n\n'
            await asyncio.sleep(5)
            yield b"data: [DONE]\n\n"

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Stall())
        return sse({"choices": [{"delta": {"content": "{}"}, "finish_reason": "stop"}]},
                   {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    provider = ModalModelProvider("wk.ws", {"m": "https://m.example.invalid"}, retry_delays_s=(0,),
                                  client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    reply = await provider.complete(model="m", system="s", user="u", max_tokens=10)
    assert reply.text == "{}" and calls["n"] == 2


def test_chat_completions_url():
    assert chat_completions_url("https://a.modal.run") == "https://a.modal.run/v1/chat/completions"
    assert chat_completions_url("https://a.modal.run/v1/") == "https://a.modal.run/v1/chat/completions"


def test_build_providers_needs_the_modal_urls():
    assert set(build_providers({"modal": "k"})) == set()
    assert set(build_providers({"modal": "k"}, modal_urls={"m": "https://x.invalid"})) == {"modal"}
    assert build_providers({"openai": "x", "gemini": "y"}) == {}


def closed(c, cid):
    t = c.get(f"/chat/conversations/{cid}", headers=H).json()
    return t if t["conversation"]["status"] == "closed" else None


def lab_record(epoch_id="e-lab") -> EpochRecord:
    card = MechanismCard(corpus="quantum", phenomenon=PHEN, refused=True, statement="missing resource", steps=[],
                         constraints=[], supported_by=[], ruled_out_by=[], falsifier="", math_claims=[], inputs=[],
                         predictions={}, prediction_units={}, confidence="none")
    referee = RefereeReport(verdict="accept", objections=[], summary="refusal is supported", artifact="card",
                            referee="validator_card", model="kimi", family="moonshot", author_model="anth-opus",
                            author_family="anthropic")
    return EpochRecord(
        epoch_id=epoch_id, spec=EpochSpec(corpus="quantum", phenomenon=PHEN), prompt_version=3, git_rev="x",
        started_at=utcnow(), finished_at=utcnow(), outcome="refused", card=card,
        checks=[CheckResult(name="Refusal shape", passed=True)],
        lab=LabRecord(agenda=Agenda(corpus="quantum", phenomenon=PHEN, question="Is there a resource?"),
                      referees=[referee], decision=EpochDecision(decision="kill", rationale="refused"),
                      authors={"card": "anth-opus"}),
    )


async def test_review_proxy_allows_only_the_faculty_roles(tmp_path):
    store, _ = await seeded_store()
    provider = ScriptedProvider("fake", lambda role, s, u: {"role_seen": role})
    settings = Settings(api_token=SecretStr(TOKEN), reviewer_token=SecretStr("rev-token-123"), state_dir=tmp_path)
    rt = await build_runtime(settings, store=store, providers={"fake": provider}, prices=lab_prices(), caps=caps(),
                             routing=lab_routing())
    rev = {"Authorization": "Bearer rev-token-123"}
    with TestClient(create_app(settings, runtime=rt)) as c:
        body = {"epoch_id": "e1", "system": "You are the independent faculty reader", "user": "x",
                "role": "faculty_reader"}
        assert c.post("/internal/review/complete", json=body, headers=rev).status_code == 200
        assert c.post("/internal/review/complete", json={**body, "role": "pi"}, headers=rev).status_code == 422
    assert provider.calls[0]["model"] == "glm"
    await rt.close()


async def test_reviewer_writes_the_faculty_verdict_before_the_proposal(tmp_path):
    record = lab_record()
    records = tmp_path / "records"
    records.mkdir()
    (records / "e-lab.record.json").write_text(record.model_dump_json())

    class Model:
        def __init__(self):
            self.roles = []

        async def complete(self, epoch_id, system, user, *, role="review"):
            self.roles.append(role)
            if role == "faculty_reader":
                return json.dumps({"approve": True, "findings": [], "rubber_stamps": []})
            return json.dumps({"passed": [], "failed": [], "prompt_edits": {}, "tool_notes": [], "code_notes": [],
                               "adopt": False})

    model = Model()
    written = await review_once(model, records, tmp_path / "reviews", routing=lab_routing())
    assert [p.name for p in written] == ["e-lab.faculty.json", "e-lab.json"]
    assert model.roles == ["review", "faculty_reader"]
    verdict = json.loads((tmp_path / "reviews" / "e-lab.faculty.json").read_text())
    assert verdict["counts"] is True and verdict["ships"] is False and verdict["decision"] == "kill"


async def test_faculty_room_runs_chair_and_reader_inside_the_audit_budget(tmp_path):
    store, _ = await seeded_store()
    settings = Settings(api_token=SecretStr(TOKEN), state_dir=tmp_path, repo_dir=tmp_path)
    provider = RoomProvider(lambda who, user, n: say(f"{who}: the refusal holds") if n == 0 else PASS)
    rt = await build_runtime(settings, store=store, providers={"fake": provider}, prices=lab_prices(), caps=caps(),
                             routing=lab_routing(lab={"faculty_hold_usd": 0.2}))
    record = lab_record("e-room")
    await LocalRecordSink(tmp_path).save(record, build_manifest(record), {})
    with TestClient(create_app(settings, runtime=rt)) as c:
        assert c.post("/chat/rooms/faculty/nope", headers=H).status_code == 404
        conv = c.post("/chat/rooms/faculty/e-room", headers=H).json()
        assert conv["participants"] == ["chair", "reader"] and conv["budget_usd"] == 0.2
        assert conv["epoch_id"] == "e-room"
        thread = wait_for(c, lambda cl: closed(cl, conv["id"]))
        assert {m["sender"] for m in thread["messages"]} == {"chair", "reader"}
        assert "Validator" not in thread["messages"][0]["content"]
        meeting = c.post("/chat/rooms/lab-meeting", json={"topic": "Casimir plates next?"}, headers=H).json()
        assert meeting["participants"] == ["pi", "researcher", "validator_a", "validator_b"]
    assert any("You are the faculty chair" in call["system"] for call in provider.calls)
    room_spend = await rt.ledger.budget(f"room-{conv['id']}")
    assert room_spend.epoch_usd_spent <= 0.2
    await rt.close()


def test_handoffs_describe_lab_objects():
    rep = RefereeReport(verdict="major", objections=[Objection(target="step:0", text="x")], summary="needs a quote",
                        artifact="card", referee="validator_card", model="kimi", family="moonshot",
                        author_model="anth-opus", author_family="anthropic")
    assert describe(rep).startswith("RefereeReport on the card (round 1): major, 1 objections")
    assert describe(EpochDecision(decision="kill", rationale="refused")) == "EpochDecision: kill. refused"


class FakeLeanstral:
    def __init__(self, proof="by norm_num"):
        self.proof = proof
        self.calls = []

    async def prove(self, statements, *, timeout_s):
        self.calls.append((statements, timeout_s))
        return [LeanProofResult(statement=s, proof=self.proof) for s in statements]


class CannedSandbox:
    def __init__(self, stdout):
        self.stdout = stdout

    async def run(self, job):
        return JobResult(id="abcdef12", kind="lean", ok=True, runs=[RunOutput(exit_code=0, stdout=self.stdout,
                         stderr="")], backend="test", elapsed_s=0.1)


async def test_leanstral_batch_is_off_by_default_and_holds_gpu_cost_when_on(tmp_path):
    ledger = await SpendLedger(lab_prices(), caps(), tmp_path / "s.sqlite").open()
    queue = LeanBatchQueue(tmp_path / "lb")
    backend = FakeLeanstral()
    assert (await run_nightly(queue, backend, ledger, LeanBatchSettings())).status == "disabled"
    on = LeanBatchSettings(enabled=True)
    assert (await run_nightly(queue, backend, ledger, on)).status == "empty"
    added = queue.add([LeanJob(epoch_id="e1", claim="2+2=4", statement=STATEMENT)] * 2)
    assert len(added) == 1 and len(queue.pending()) == 1  # deduplicated by statement
    sandbox = CannedSandbox("'two_add_two' depends on axioms: [propext]")
    run = await run_nightly(queue, backend, ledger, on, sandbox=sandbox)
    assert run.status == "ran" and run.proved == 1 and backend.calls[0][1] == 600
    assert 0 <= run.usd <= on.hold_usd() and queue.pending() == []
    totals = await ledger.totals()
    assert totals["day_usd"] == pytest.approx(run.usd)  # the hold settled to elapsed time, capped at the hold


async def test_leanstral_proofs_count_only_after_they_compile(tmp_path):
    bad = await compile_proofs(CannedSandbox("'two_add_two' depends on axioms: [sorryAx]"),
                               [LeanProofResult(statement=STATEMENT, proof="by sorry_free_lie")])
    assert bad[0].status == "failed"
    empty = await compile_proofs(CannedSandbox(""), [LeanProofResult(statement=STATEMENT, proof=None)])
    assert empty[0].status == "failed"


async def test_failed_leanstral_batch_keeps_the_queue_and_bills_the_hold(tmp_path):
    class Down:
        async def prove(self, statements, *, timeout_s):
            raise httpx.ConnectError("endpoint down")

    ledger = await SpendLedger(lab_prices(), caps(), tmp_path / "s.sqlite").open()
    queue = LeanBatchQueue(tmp_path / "lb")
    queue.add([LeanJob(epoch_id="e1", claim="c", statement=STATEMENT)])
    settings = LeanBatchSettings(enabled=True)
    run = await run_nightly(queue, Down(), ledger, settings)
    assert run.status == "error" and len(queue.pending()) == 1 and run.usd == settings.hold_usd()
    assert (await run_nightly(queue, None, ledger, settings)).error == "no Leanstral endpoint configured"
