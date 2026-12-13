"""Regression tests: unsolvable exercises, stale previews, parameter changes, media uploads."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import bot
from agents import orchestrator as orch
from tests.test_workflow import new_session


def vague(title="Dual encoder"):
    return {"title": title, "minutes": 10, "slides": [5],
            "instructions": "Given 3 documents, 2 queries and 1 model, use the provided vectors to rank them.",
            "expected_answer": "The correct document ranks first."}


@pytest.fixture
def planned(fake_search):
    s = new_session()
    orch.run_plan(s)
    bot.SESSIONS.clear()
    bot.AWAITING.clear()
    bot.SESSIONS["test"] = s
    return s


def fake_update(data=None):
    message = SimpleNamespace(reply_text=AsyncMock(), chat_id="test")
    query = SimpleNamespace(data=data, message=message, answer=AsyncMock(), edit_message_reply_markup=AsyncMock())
    chat = SimpleNamespace(id="test", send_message=AsyncMock())
    return SimpleNamespace(effective_chat=chat, message=message, callback_query=query)


def fake_context():
    return SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock(), send_document=AsyncMock(),
                                               send_chat_action=AsyncMock()), args=[])


def test_vague_exercise_replaced_by_solvable_one(planned):
    plan = {"exercises": [vague()], "plan": [{"type": "exercise", "activity": "Implement it", "minutes": 12}]}
    orch._finalize_exercises(planned, plan)
    [ex] = plan["exercises"]
    assert orch._is_concrete(ex) and ex["minutes"] == 12
    assert plan["plan"][0]["activity"] == f"Exercise: {ex['title']}"
    # the answer key points every concept at the description that belongs to it
    by_letter = dict(part.split(") ", 1) for part in ex["instructions"].split("Descriptions: ")[1].split("; "))
    concepts = {c["name"]: c["description"] for c in planned.concept_map["concepts"]}
    for pair in ex["expected_answer"].split("; "):
        name, letter = pair.split(" → ")
        assert by_letter[letter].strip("'") == concepts[name]


def test_off_topic_exercise_rejected(planned):
    chemistry = {"instructions": "d1='NaCl dissolves in water', d2='Salt crystals melt ice'. Query: 'chemical reaction'"}
    assert not orch._is_on_topic(chemistry, orch._slide_vocab(planned))


def test_concept_slides_must_mention_concept(planned):
    concepts = [{"name": "Positional encoding", "slides": [1, 2, 3]}]
    orch._anchor_concept_slides(planned, concepts)
    text = {x.number: x.text.lower() for x in planned.slides}
    assert concepts[0]["slides"] and all("positional" in text[n] for n in concepts[0]["slides"])


@pytest.mark.parametrize("name,value", [("duration", "60"), ("audience", "4th-year CS"), ("language", "hy")])
def test_changing_parameter_invalidates_preview(planned, name, value):
    orch.approve(planned)
    asyncio.run(bot.apply_param(fake_update(), fake_context(), name, value))
    assert planned.markdown is None and not planned.approved
    with pytest.raises(RuntimeError):
        orch.send(planned)
    assert (planned.summary is None) == (name == "language")


def test_outdated_button_does_nothing(planned, monkeypatch):
    sent = []
    monkeypatch.setattr(orch, "send", lambda s: sent.append(s) or "sent")
    old = planned.preview_id
    orch.run_plan(planned)
    asyncio.run(bot.on_button(fake_update(f"approve:{old}"), fake_context()))
    assert not sent and not planned.approved
    asyncio.run(bot.on_button(fake_update(f"approve:{planned.preview_id}"), fake_context()))
    assert len(sent) == 1


def test_busy_session_rejects_changes(planned):
    planned.busy = True
    asyncio.run(bot.apply_param(fake_update(), fake_context(), "duration", "60"))
    asyncio.run(bot.reset(fake_update(), fake_context()))
    assert planned.params.duration == 90 and bot.SESSIONS["test"] is planned


def test_failed_regeneration_leaves_nothing_sendable(planned):
    import llm_backend
    from tests.fakes import FakeLLM
    orch.approve(planned)
    llm_backend.set_backend(FakeLLM(fail_on="planning ONE class session"))
    context = fake_context()
    asyncio.run(bot.on_button(fake_update(f"regen:{planned.preview_id}"), context))
    assert planned.markdown is None and not planned.approved and not planned.busy


def test_photo_gets_a_reply():
    update = fake_update()
    asyncio.run(bot.on_media(update, fake_context()))
    assert "not supported" in update.message.reply_text.await_args.args[0]


def test_env_example_enables_arxiv():
    from pathlib import Path
    env = (Path(__file__).resolve().parents[1] / ".env.example").read_text()
    assert "arxiv" in env.split("SEARCH_PROVIDERS=")[1].splitlines()[0]
