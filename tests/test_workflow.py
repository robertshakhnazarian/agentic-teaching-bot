"""Evaluation / regression tests.  Run:  pytest -q
Covers the required functional, grounding and failure tests offline."""
import os
from pathlib import Path

import pytest

os.environ.setdefault("LOG_DIR", "/tmp/teachbot_test_logs")

import llm_backend
from agents import orchestrator as orch
from tools import web_search
from tools.email import EmailError, send_email
from tools.slides import SlideIndex, SlideParseError, parse_slides
from tests.fakes import FAKE_RESULTS, FakeLLM

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "sample_slides.pdf"


@pytest.fixture(autouse=True)
def _sample_exists():
    if not SAMPLE.exists():
        import subprocess, sys
        subprocess.run([sys.executable, str(ROOT / "examples" / "make_sample_slides.py")], check=True)


def new_session(llm=None):
    llm_backend.set_backend(llm or FakeLLM())
    s = orch.Session(chat_id="test")
    s.params = orch.Params(90, "4th-year Data Science and Computer Science undergraduates, AUA College of Science and Engineering", "English", "prof@example.com")
    orch.ingest(s, SAMPLE)
    return s


# ---------------------------------------------------------------- slides / RAG
def test_parse_and_retrieve():
    slides = parse_slides(SAMPLE)
    assert len(slides) == 12 and "Scaled dot-product" in slides[4].text
    top = SlideIndex(slides).search("softmax sqrt d_k scaling dot products", k=1)[0][0]
    assert top.slide == 5


@pytest.mark.parametrize("name,content,msg", [
    ("notes.txt", b"hello", "Unsupported"),
    ("broken.pdf", b"this is not a pdf at all" * 10, "Could not read PDF"),
    ("empty.pdf", b"", "empty"),
])
def test_bad_files(tmp_path, name, content, msg):
    f = tmp_path / name
    f.write_bytes(content)
    with pytest.raises(SlideParseError, match=msg):
        parse_slides(f)


def test_image_only_pdf(tmp_path):
    from reportlab.pdfgen import canvas
    f = tmp_path / "scan.pdf"
    c = canvas.Canvas(str(f)); c.rect(10, 10, 100, 100); c.showPage(); c.save()
    with pytest.raises(SlideParseError, match="scanned"):
        parse_slides(f)


# -------------------------------------------------------------------- workflow
def test_full_workflow(fake_search):
    s = new_session()
    md = orch.run_plan(s)
    assert s.stage == orch.Stage.PREVIEW and not s.approved
    for section in ("Learning objectives", "Timed plan", "Exercise", "Supporting resources", "Grounding report"):
        assert section in md
    # timing repaired to exactly the requested duration (fake LLM returned 80 min)
    assert sum(it["minutes"] for it in s.plan["plan"]) == 90
    assert s.plan["plan"][-1]["end"] == 90
    # hallucinated slide 42 / 99 dropped, valid ones kept
    assert all(n <= 12 for it in s.plan["plan"] for n in it["slides"])
    # >= 3 resources, all URLs come from the search results (index 77 ignored)
    urls = {r.url for r in FAKE_RESULTS}
    assert len(s.resources) >= 3 and all(r["url"] in urls for r in s.resources)
    assert not any("Silicon_Valley" in r["url"] for r in s.resources)  # off-topic result filtered
    assert s.grounding["counts"]["slides"] >= 3
    assert s.email_body and "Teaching package" in s.email_subject
    # 30-min lecture block (fake draft) -> a concept check was inserted, total still 90 min
    assert any(it["activity"].startswith("Concept check") for it in s.plan["plan"])
    assert sum(it["minutes"] for it in s.plan["plan"]) == 90
    assert "q=[1,0]" in s.plan["exercises"][0]["instructions"]  # exercise made concrete


def test_failed_web_search_does_not_crash(monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("network down")
    monkeypatch.setattr(web_search, "_provider_order", lambda: ["ddg"])
    monkeypatch.setitem(web_search.PROVIDERS, "ddg", boom)
    s = new_session()
    md = orch.run_plan(s)
    assert s.stage == orch.Stage.PREVIEW and s.resources == []
    assert "Web search was unavailable" in md
    assert any("Web search failed" in e for e in s.errors)


def test_llm_down_sets_error_state(fake_search):
    s = new_session(FakeLLM(fail_on="summarize this part"))
    with pytest.raises(llm_backend.LLMError):
        orch.run_plan(s)
    assert s.stage == orch.Stage.ERROR and s.errors


def test_json_repair_retry(fake_search):
    s = new_session(FakeLLM(garbage_first=True))
    orch.run_plan(s)
    assert s.stage == orch.Stage.PREVIEW


def test_missing_email_blocks_plan():
    s = new_session()
    s.params.email = "not-an-email"
    with pytest.raises(RuntimeError, match="email"):
        orch.run_plan(s)


# ------------------------------------------------------------------- email
def test_send_requires_approval(fake_search, monkeypatch, tmp_path):
    monkeypatch.setenv("EMAIL_DRY_RUN", "1")
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    s = new_session()
    orch.run_plan(s)
    with pytest.raises(RuntimeError, match="approved"):
        orch.send(s)
    orch.approve(s)
    status = orch.send(s)
    assert "DRY RUN" in status and s.stage == orch.Stage.SENT
    eml = list((tmp_path / "outbox").glob("*.eml"))[0].read_text(errors="ignore")
    assert "teaching_package.md" in eml and "prof@example.com" in eml


def test_email_tool_guards():
    with pytest.raises(EmailError, match="confirmed"):
        send_email("a@b.com", "s", "b")
    with pytest.raises(EmailError, match="Invalid"):
        send_email("nope", "s", "b", confirmed=True)


# ---------------------------------------------------------------- helpers
def test_extract_json_variants():
    from llm_backend import extract_json
    assert extract_json('blah ```json\n{"a": [1,2,],}\n``` end') == {"a": [1, 2]}
    assert extract_json("<think>x</think>[1, 2]".split("</think>")[1]) == [1, 2]
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_check_plan_rescales():
    plan = {"plan": [{"minutes": 10, "type": "intro"}, {"minutes": 10, "type": "recap"}],
            "learning_objectives": ["a", "b"], "exercises": [], "title": "t"}
    fixed, issues = orch.check_plan(plan, 60, {1})
    assert sum(i["minutes"] for i in fixed["plan"]) == 60
    assert any("no exercise" in i for i in issues)


def test_spelling_repair_against_slides():
    s = new_session()
    vocab = orch._slide_vocab(s)
    assert orch.fix_spelling("BERTT and RETR++ tutorial", vocab | {"retro"}) == "BERT and RETRO++ tutorial"
    assert orch.fix_spelling("explain the softmax", vocab) == "explain the softmax"  # normal words untouched


def test_offtopic_filter():
    from tools.web_search import SearchResult, relevance
    kw = {"retrieval", "language", "retro", "dense", "bm25"}
    good = SearchResult("RETRO: Improving language models by retrieving", "u", "retrieval from trillions", "x")
    bad = SearchResult("An experimental census of retrons", "u", "DNA production in bacteria", "x")
    assert relevance(good, kw) >= 2 and relevance(bad, kw) < 2


def test_slide_range_format_and_concreteness():
    assert orch._fmt_slides([21, 22, 23, 24, 30]) == "S21–S24, S30"
    assert orch._is_concrete({"instructions": "q=[1,0]; k=[2,0] compute"})
    assert not orch._is_concrete({"instructions": "Given the following toy dataset, implement a model."})


def test_parse_duration():
    pytest.importorskip("telegram")
    from bot import parse_duration
    assert parse_duration("90") == 90 and parse_duration("1h30") == 90
    assert parse_duration("1.5h") == 90 and parse_duration("abc") is None and parse_duration("5") is None
