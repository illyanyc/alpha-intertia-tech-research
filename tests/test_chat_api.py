from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import SecretStr

from agentfakes import caps, prices, routing, seeded_store
from chatfakes import PASS, RoomProvider, say
from research.api import create_app
from research.config import Settings
from research.runtime import build_runtime
from test_dashboard import wait_for

TOKEN = "chat-token-123456"
H = {"Authorization": f"Bearer {TOKEN}"}
CHAT = Path(__file__).resolve().parents[1] / "dashboard" / "chat.html"
ROOM = {"title": "Plates", "topic": "Casimir pressure between plates",
        "participants": [{"name": "research", "role": "research"}, {"name": "solver", "role": "solver"}]}


def talk_then_pass(who, user, n):
    return say(f"{who} point") if n == 0 else PASS


async def make(tmp_path, script=talk_then_pass, confirmed=True, memory=False):
    store, _ = await seeded_store()
    settings = Settings(api_token=SecretStr(TOKEN), state_dir=tmp_path, repo_dir=tmp_path, chat_memory_index=memory)
    rt = await build_runtime(settings, store=store, providers={"fake": RoomProvider(script)},
                             prices=prices(confirmed), caps=caps(), routing=routing())
    return settings, rt


def closed(c, cid):
    t = c.get(f"/chat/conversations/{cid}", headers=H).json()
    return t if t["conversation"]["status"] == "closed" else None


async def test_chat_page_is_served_with_strict_headers_and_no_innerhtml(tmp_path):
    settings, rt = await make(tmp_path)
    with TestClient(create_app(settings, runtime=rt)) as c:
        r = c.get("/chat")
        assert r.status_code == 200 and "Agent conversations" in r.text
        assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
        assert 'href="/chat"' in c.get("/").text
        assert c.get("/chat/conversations").status_code == 401
    source = CHAT.read_text()
    assert "innerHTML" not in source and "insertAdjacentHTML" not in source and "eval(" not in source
    assert "localStorage" not in source


async def test_room_runs_and_is_readable_as_thread_graph_and_export(tmp_path):
    settings, rt = await make(tmp_path)
    assert rt.rooms.runner.models is not rt.models  # rooms never write into an epoch's trace
    with TestClient(create_app(settings, runtime=rt)) as c:
        conv = c.post("/chat/rooms", json=ROOM, headers=H).json()
        assert conv["status"] == "running" and conv["budget_usd"] == 0.5
        thread = wait_for(c, lambda cl: closed(cl, conv["id"]))
        assert thread["conversation"]["stop_reason"].startswith("consensus") and len(thread["messages"]) == 4
        listed = c.get("/chat/conversations?kind=room", headers=H).json()
        assert listed[0]["messages"] == 4 and listed[0]["cost_usd"] > 0
        graph = c.get(f"/chat/graph?conversation_id={conv['id']}", headers=H).json()
        assert {n["id"] for n in graph["nodes"]} == {"research", "solver"} and len(graph["flow"]) == 4
        doc = c.get("/chat/export", headers=H).json()
        assert doc["schema_version"] == 1 and len(doc["conversations"]) == 1
        again = c.post("/chat/import", json=doc, headers=H).json()
        assert again == {"conversations": 1, "messages_added": 0, "messages_skipped": 4}
        assert c.get("/chat/rooms/running", headers=H).json() == {"running": []}
        assert c.post(f"/chat/rooms/{conv['id']}/stop", headers=H).json() == {"stopped": False}
    assert (tmp_path / "conversations" / f"{conv['id']}.jsonl").exists() and (tmp_path / "chat.sqlite").exists()

    settings2, rt2 = await make(tmp_path / "other")
    with TestClient(create_app(settings2, runtime=rt2)) as c:
        added = c.post("/chat/import", json=doc, headers=H).json()
        assert added["messages_added"] == 4
        assert len(c.get(f"/chat/conversations/{conv['id']}", headers=H).json()["messages"]) == 4


async def test_room_errors_map_to_http_codes(tmp_path):
    settings, rt = await make(tmp_path)
    with TestClient(create_app(settings, runtime=rt)) as c:
        bad_role = {**ROOM, "participants": [*ROOM["participants"], {"name": "x", "role": "nope"}]}
        assert c.post("/chat/rooms", json=bad_role, headers=H).status_code == 400
        assert c.post("/chat/rooms", json={**ROOM, "epoch_id": "nope-123"}, headers=H).status_code == 404
        one = {**ROOM, "participants": ROOM["participants"][:1]}
        assert c.post("/chat/rooms", json=one, headers=H).status_code == 422
        assert c.get("/chat/conversations/..%2Fetc", headers=H).status_code == 404
        assert c.get("/chat/conversations/r-missing", headers=H).status_code == 404
        assert c.get("/chat/memory/search?q=x", headers=H).status_code == 503
        bad = {"format": "research.conversations", "schema_version": 7, "conversations": []}
        assert c.post("/chat/import", json=bad, headers=H).status_code == 422
    settings, rt = await make(tmp_path / "u", confirmed=False)
    with TestClient(create_app(settings, runtime=rt)) as c:
        r = c.post("/chat/rooms", json=ROOM, headers=H)
        assert r.status_code == 409 and "confirmed" in r.text


async def test_memory_search_finds_closed_rooms(tmp_path):
    settings, rt = await make(tmp_path, memory=True)
    with TestClient(create_app(settings, runtime=rt)) as c:
        conv = c.post("/chat/rooms", json=ROOM, headers=H).json()
        wait_for(c, lambda cl: closed(cl, conv["id"]))
        rows = c.get("/chat/memory/search?q=Casimir", headers=H).json()
        assert rows[0]["conversation_id"] == conv["id"]
