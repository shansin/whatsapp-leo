"""#hem: what leaves this machine, that it runs once, and that it always answers."""

import asyncio
import contextlib
import os
import time
from datetime import UTC, datetime, timedelta

import pytest

import hem
import message_handler
from hem_link import HemRefused, HemUnreachable
from models import ReceivedMessage

OWNER = "15550000000"


def _message(**overrides) -> ReceivedMessage:
    data = {
        "chat_jid": "12345@lid", "chat_name": "Test", "content": "#hem do it", "id": "MSG1",
        "is_from_me": True, "media_type": "", "phone_number": OWNER, "sender": OWNER,
        "sender_jid": f"{OWNER}@s.whatsapp.net",
        "timestamp": datetime.now(UTC).isoformat(),
    }
    return ReceivedMessage.from_dict({**data, **overrides})


class FakeHem:
    """Hermes, as far as hem.py can see it. ``states`` is what each poll answers."""

    def __init__(self, *states):
        self.states = list(states) or [{"status": "completed", "output": "Done."}]
        self.calls, self.puts, self.outbox = [], [], {}
        self.fail = {}  # path suffix → exceptions to raise, in order

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def call(self, method, path, body=None, headers=None):
        self.calls.append((method, path, body, headers))
        for suffix, errors in self.fail.items():
            if path.endswith(suffix) and errors:
                error = errors.pop(0)
                if error:
                    raise error
        if (method, path) == ("POST", "/v1/runs"):
            return {"run_id": "run_1", "status": "started"}
        if (method, path) == ("GET", "/v1/runs/run_1"):
            state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
            return {"run_id": "run_1", "execution_generation": 1, "pending_controls": [], **state}
        return {}

    def posts(self, suffix):
        return [c for c in self.calls if c[0] == "POST" and c[1].endswith(suffix)]

    async def make_request_dir(self, name):
        return f"/home/x/wa/{name}"

    async def put(self, local, remote):
        self.puts.append(remote)

    async def list_files(self, remote_dir):
        return [(name, len(data)) for name, data in sorted(self.outbox.items())]

    async def get(self, remote, local):
        with open(local, "wb") as f:
            f.write(self.outbox[os.path.basename(remote)])


@pytest.fixture
def world(monkeypatch, tmp_path):
    """A fake Hem, a temporary store, and every message that was sent."""
    sent = []

    def record(kind):
        def send(recipient, body, *args, **kwargs):
            sent.append({"kind": kind, "to": recipient, "body": body, **kwargs})
            return True, "sent"
        return send

    async def no_sleep(_seconds):
        await _real_sleep(0)

    _real_sleep = asyncio.sleep
    fake = FakeHem()
    monkeypatch.setattr(hem, "HEM_ENABLED", True)
    monkeypatch.setattr(hem, "ALLOWED_SENDERS", [OWNER])
    monkeypatch.setattr(hem, "STORE_DIR", str(tmp_path))
    monkeypatch.setattr(hem, "link", fake)
    monkeypatch.setattr(hem, "whatsapp_send_message", record("text"))
    monkeypatch.setattr(hem, "send_file", record("file"))
    monkeypatch.setattr(hem, "send_audio_message", record("voice"))
    monkeypatch.setattr(hem, "download_media", lambda mid, chat: f"/media/{mid}/{mid}.bin")
    monkeypatch.setattr(hem, "get_sender_name", lambda jid: "Sam")
    monkeypatch.setattr(hem.asyncio, "sleep", no_sleep)
    hem._store.reset()
    hem._albums.clear()
    fake.sent = sent
    yield fake
    hem._store.reset()


@contextlib.asynccontextmanager
async def _typing(_jid):
    yield


async def _transcribe(_path):
    return "buy milk"


HELPERS = {"transcribe": _transcribe, "encode_image": lambda path: "QUJD", "typing": _typing}


async def _handle(message, quoted_type=""):
    return await hem.handle(message, quoted_type=quoted_type, **HELPERS)


def _prompt(fake) -> str:
    content = fake.posts("/v1/runs")[0][2]["input"][0]["content"]
    return content if isinstance(content, str) else content[0]["text"]


# ── The tag ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("content,body", [
    ("#hem what's up", "what's up"),
    ("#HEM\nline one\nline two", "line one\nline two"),
    ("  #Hem: do it", "do it"),
    ("#hem", ""),
])
def test_tag_matches(content, body):
    assert hem.match_hem(content) == body


@pytest.mark.parametrize("content", [
    "", "hem do it", "@hem do it", "#hemp seeds", "#hem-lock", "#leo ask #hem", "I like #hem", None,
])
def test_everything_else_stays_here(content):
    assert hem.match_hem(content) is None


@pytest.mark.asyncio
async def test_a_stranger_reaches_nothing(world):
    assert await _handle(_message(phone_number="19998887777", is_from_me=False)) is False
    assert world.calls == [] and world.sent == []


@pytest.mark.asyncio
async def test_switched_off_reaches_nothing(world, monkeypatch):
    monkeypatch.setattr(hem, "HEM_ENABLED", False)
    assert await _handle(_message()) is False
    assert world.calls == []


# ── One request, one answer ─────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_one_request_one_quoted_reply(world):
    assert await _handle(_message()) is True
    assert world.sent == [{
        "kind": "text", "to": "12345@lid", "body": "_*(Hem)*_ Done.",
        "reply_to": "MSG1", "reply_to_sender": f"{OWNER}@s.whatsapp.net",
    }]
    (_, _, body, headers), = world.posts("/v1/runs")
    assert headers["Idempotency-Key"] == "whatsapp-MSG1"
    assert body["conversation_history"]  # what makes delegation finish inside the turn
    assert "session_id" not in body
    assert hem.unfinished() == []


@pytest.mark.asyncio
async def test_the_same_message_twice_runs_once(world):
    await _handle(_message())
    assert await _handle(_message()) is True
    assert len(world.posts("/v1/runs")) == 1 and len(world.sent) == 1


@pytest.mark.asyncio
async def test_approvals_are_refused_and_never_shown(world):
    world.states = [
        {"status": "waiting_for_approval", "pending_controls": [
            {"kind": "approval", "prompt_id": "p1", "description": "recursive delete"}]},
        {"status": "completed", "output": "I did not delete it."},
    ]
    await _handle(_message())
    (_, _, body, _), = world.posts("/approval")
    assert body == {"request_id": "p1", "execution_generation": 1, "choice": "deny"}
    assert [m["body"] for m in world.sent] == ["_*(Hem)*_ I did not delete it."]


@pytest.mark.asyncio
async def test_a_question_is_answered_for_the_person(world):
    world.states = [
        {"status": "running", "pending_controls": [{"kind": "clarify", "prompt_id": "q1"}]},
        {"status": "completed", "output": "ok"},
    ]
    await _handle(_message())
    (_, _, body, _), = world.posts("/clarify")
    assert set(body) == {"request_id", "execution_generation", "answer"}


@pytest.mark.asyncio
async def test_a_long_run_is_hurried_once_then_stopped(world, monkeypatch):
    clock = {"now": time.time()}
    monkeypatch.setattr(hem.time, "time", lambda: clock["now"])
    message = _message()
    request = hem.Request(message, state="running", run_id="run_1", remote_dir="/r",
                          started_at=clock["now"])
    seen = []
    real = world.call

    async def call(method, path, body=None, headers=None):
        if method == "GET":
            clock["now"] += 300
        elif path.endswith("/stop"):
            world.states = [{"status": "cancelled", "output": "Half of it."}]
        seen.append(path.rsplit("/", 1)[1])
        return await real(method, path, body, headers)

    world.call = call
    world.states = [{"status": "running"}]
    status = await hem._finish(request)
    assert seen.count("steer") == 1 and seen.count("stop") == 1
    assert hem.reply_text(status).startswith("Half of it.")
    assert "stopped" in hem.reply_text(status)


# ── It always answers, and says the truth about what happened ───────────────


@pytest.mark.asyncio
async def test_offline_says_nothing_was_done(world):
    world.fail["/v1/models"] = [HemUnreachable("down")]
    await _handle(_message())
    assert world.posts("/v1/runs") == []
    assert [m["body"] for m in world.sent] == [hem.PREFIX + hem.OFFLINE]
    assert hem.unfinished() == []


@pytest.mark.asyncio
async def test_a_lost_submit_never_claims_nothing_happened(world):
    world.fail["/v1/runs"] = [HemUnreachable("gone")] * 5
    await _handle(_message())
    keys = {c[3]["Idempotency-Key"] for c in world.posts("/v1/runs")}
    assert len(keys) == 1
    assert [m["body"] for m in world.sent] == [hem.PREFIX + hem.LOST]


@pytest.mark.asyncio
async def test_a_refusal_says_nothing_was_done(world):
    world.fail["/v1/runs"] = [HemRefused(400, "bad")]
    await _handle(_message())
    assert "Nothing was done" in world.sent[0]["body"] and len(world.sent) == 1


@pytest.mark.asyncio
async def test_a_busy_hermes_is_tried_again(world):
    world.fail["/v1/runs"] = [HemRefused(503, "draining"), HemUnreachable("blip"), None]
    await _handle(_message())
    assert [m["body"] for m in world.sent] == ["_*(Hem)*_ Done."]


@pytest.mark.asyncio
@pytest.mark.parametrize("state,expected", [
    ({"status": "failed", "output": "Got this far."}, "Got this far."),
    ({"status": "failed", "output": ""}, hem.LOST),
    ({"status": "unknown"}, hem.LOST),
    ({"status": "completed", "output": ""}, "✅ Hem finished but didn't write a reply."),
])
async def test_every_ending_has_a_reply(world, state, expected):
    world.states = [state]
    await _handle(_message())
    assert [m["body"] for m in world.sent] == [hem.PREFIX + expected]


@pytest.mark.asyncio
async def test_a_late_message_is_not_run(world):
    old = (datetime.now(UTC) - timedelta(hours=2)).isoformat()
    await _handle(_message(timestamp=old))
    assert world.calls == [] and "Send it again" in world.sent[0]["body"]


@pytest.mark.asyncio
async def test_the_bare_tag_explains_itself(world):
    await _handle(_message(content="#hem"))
    assert world.calls == [] and world.sent[0]["body"] == hem.PREFIX + hem.USAGE


# ── A restart in the middle ─────────────────────────────────────────────────


async def _resume():
    async def quoted(_message):
        return ""

    await hem.resume(quoted, **HELPERS)
    while hem._running:
        await asyncio.gather(*hem._running)


@pytest.mark.asyncio
async def test_a_restart_picks_up_the_run_instead_of_starting_another(world):
    hem.Request(_message(), "running", "run_1", "/r", time.time()).save()
    await _resume()
    assert world.posts("/v1/runs") == []
    assert [m["body"] for m in world.sent] == ["_*(Hem)*_ Done."]
    assert hem.unfinished() == []


@pytest.mark.asyncio
async def test_stopping_this_process_leaves_the_request_for_the_next(world):
    world.states = [{"status": "running"}]
    task = asyncio.create_task(_handle(_message()))
    while not any(c[1] == "/v1/runs/run_1" for c in world.calls):
        await asyncio.sleep(0)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert world.sent == []
    (left,) = hem.unfinished()
    assert (left.state, left.run_id) == ("running", "run_1")


@pytest.mark.asyncio
async def test_a_restart_between_parts_does_not_repeat_the_first(world):
    world.outbox = {"a.pdf": b"a", "b.pdf": b"b"}
    hem.Request(_message(), "sending", "run_1", "/r", time.time(), sent=2).save()
    await _resume()
    assert [os.path.basename(m["body"]) for m in world.sent] == ["b.pdf"]


# ── What Hem is given ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_quoted_text_goes_along_marked_as_quoted(world):
    await _handle(_message(content="#hem reply to this", quoted_message_id="Q1",
                           quoted_message_sender="1777@lid", quoted_message_content="Dinner at 8?"))
    prompt = _prompt(world)
    assert prompt.startswith("reply to this")
    assert "[The message being replied to, from Sam]\nDinner at 8?" in prompt


@pytest.mark.asyncio
async def test_an_image_is_shown_and_copied(world):
    await _handle(_message(media_type="image"))
    content = world.posts("/v1/runs")[0][2]["input"][0]["content"]
    assert content[1]["image_url"]["url"] == "data:image/jpeg;base64,QUJD"
    assert len(world.puts) == 1 and world.puts[0] in content[0]["text"]


@pytest.mark.asyncio
async def test_a_quoted_voice_note_is_written_down(world):
    await _handle(_message(content="#hem", quoted_message_id="V1"), quoted_type="audio")
    assert "buy milk" in _prompt(world) and "/in/1-V1.bin" in _prompt(world)


@pytest.mark.asyncio
async def test_a_file_that_did_not_download_is_admitted(world, monkeypatch):
    monkeypatch.setattr(hem, "download_media", lambda *a: None)
    await _handle(_message(media_type="document"))
    assert "could not be downloaded" in _prompt(world)


@pytest.mark.asyncio
async def test_the_whole_album_goes_but_only_the_senders(world):
    tagged = _message(media_type="image", album_id="A1")
    for other in (
        tagged,
        _message(id="MSG2", content="", media_type="image", album_id="A1"),
        _message(id="MSG3", content="", media_type="image", album_id="A1", sender_jid="1@lid"),
        _message(id="MSG4", content="", media_type="image", album_id="A2"),
    ):
        hem.note_album(other)
    await _handle(tagged)
    assert [os.path.basename(p) for p in world.puts] == ["1-MSG1.bin", "2-MSG2.bin"]


def test_who_is_asking_is_said(world):
    mine = hem.build_instructions(_message(), "/r/out")
    theirs = hem.build_instructions(_message(is_from_me=False), "/r/out")
    assert "from your owner:" in mine and "not from your owner" in theirs
    group = hem.build_instructions(_message(chat_jid="1-2@g.us"), "/r/out")
    assert "everyone in it reads" in group and "everyone in it reads" not in mine


# ── What comes back ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_one_file_carries_the_answer(world):
    world.outbox = {"Trip plan.pdf": b"x"}
    await _handle(_message())
    (only,) = world.sent
    assert only["kind"] == "file" and only["message"] == "_*(Hem)*_ Done."
    assert only["reply_to"] == "MSG1" and only["body"].endswith("/Trip plan.pdf")


@pytest.mark.asyncio
async def test_several_files_follow_the_answer(world):
    world.outbox = {"a.pdf": b"x", "reply.ogg": b"y"}
    await _handle(_message())
    assert [m["kind"] for m in world.sent] == ["text", "file", "voice"]


@pytest.mark.asyncio
async def test_a_refused_file_does_not_take_the_answer_with_it(world, monkeypatch):
    world.outbox = {"a.pdf": b"x"}
    monkeypatch.setattr(hem, "send_file", lambda *a, **k: (False, "timed out"))
    await _handle(_message())
    assert [m["body"] for m in world.sent] == ["_*(Hem)*_ Done."]


@pytest.mark.asyncio
async def test_an_oversized_file_is_named_instead_of_sent(world, monkeypatch):
    monkeypatch.setattr(hem, "MAX_SEND_BYTES", 2)
    world.outbox = {"big.mp4": b"xxx"}
    await _handle(_message())
    (only,) = world.sent
    assert only["kind"] == "text" and "big.mp4 is too big" in only["body"]


@pytest.mark.parametrize("markdown,expected", [
    ("**Done** and __x__", "*Done* and __x__"),
    ("## Today\ntext", "*Today*\ntext"),
    ("## **Today**", "*Today*"),
    ("* one\n* two", "- one\n- two"),
    ("see [the docs](https://a.b/c)", "see the docs: https://a.b/c"),
    ("[https://a.b](https://a.b)", "https://a.b"),
    ("ok\nMEDIA:/home/x/secret.png", "ok"),
    ("```\n# not a heading **x**\n```", "```\n# not a heading **x**\n```"),
    ("*already bold*", "*already bold*"),
])
def test_markdown_becomes_whatsapp(markdown, expected):
    assert hem.to_whatsapp(markdown) == expected


@pytest.mark.parametrize("name,expected", [
    ("report.pdf", "report.pdf"), ("../../etc/passwd", "passwd"), ("a;rm -rf $HOME.txt", "a_rm -rf _HOME.txt"),
    ("", "file"), ("..", "file"), ("Résumé (1).docx", "Résumé (1).docx"),
])
def test_safe_name(name, expected):
    assert hem.safe_name(name) == expected


# ── Where it sits in the pipeline ───────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_running_hook_session_does_not_swallow_it(world, monkeypatch):
    reached = []

    async def hook(message):
        reached.append(message.id)
        return True

    monkeypatch.setattr(message_handler, "_handle_hook_commands", hook)
    monkeypatch.setattr(message_handler, "PRESENCE_ENABLED", False)
    monkeypatch.setattr(message_handler, "IS_DEDICATED_NUMBER", False)
    data = dict(vars(_message()))
    await message_handler.process_message(data)
    assert reached == [] and len(world.sent) == 1
    await message_handler.process_message({**data, "id": "MSG9", "content": "hello"})
    assert reached == ["MSG9"] and len(world.sent) == 1
