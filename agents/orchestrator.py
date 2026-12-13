"""Agent orchestrator: an explicit, debuggable finite-state workflow.

    IDLE --upload--> SLIDES_READY --/plan--> RUNNING --> PREVIEW --approve--> APPROVED --/send--> SENT
                                                 \\--error--> ERROR (state + message kept for /status)

RUNNING executes these steps, each traced (tools/logger.py) and each with a fallback:
  1. ingest        slides -> per-slide text, chunks, BM25 index          (tool: slides)
  2. summarize     map-reduce summary with [S#] references               (LLM)
  3. concept_map   concepts, prerequisites, relations                    (LLM)
  4. plan_draft    timed plan; context retrieved per concept from index  (LLM + tool: slides retrieval)
  5. research      LLM writes queries -> search -> LLM picks by index    (LLM + tool: web_search)
  6. revise        deterministic checks + LLM critic/rewriter            (LLM + code)
  7. grounding     verify every slide citation against slide text        (code)
  8. render        Markdown package + email draft -> preview             (LLM + code)
Email sending is a separate, user-confirmed action (tool: email).
"""
from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable

import llm_backend as llm
from agents import prompts as P
from tools import web_search
from tools.email import is_valid_email, send_email, EmailError
from tools.logger import Tracer, log
from tools.slides import (Slide, SlideIndex, parse_slides, slides_as_text, tokenize)

Progress = Callable[[str], None]


class Stage(str, Enum):
    IDLE = "idle"
    SLIDES_READY = "slides_ready"
    RUNNING = "running"
    PREVIEW = "preview (waiting for approval)"
    APPROVED = "approved"
    SENT = "sent"
    ERROR = "error"


@dataclass
class Params:
    duration: int | None = None
    audience: str | None = None
    language: str = "English"
    email: str | None = None

    def missing(self) -> list[str]:
        m = []
        if not self.duration:
            m.append("duration")
        if not self.audience:
            m.append("audience")
        if not self.language:
            m.append("language")
        if not is_valid_email(self.email):
            m.append("email")
        return m


@dataclass
class Session:
    chat_id: int | str
    stage: Stage = Stage.IDLE
    file_name: str | None = None
    slides: list[Slide] = field(default_factory=list)
    index: SlideIndex | None = None
    params: Params = field(default_factory=Params)
    summary: dict | None = None
    concept_map: dict | None = None
    plan: dict | None = None
    resources: list[dict] = field(default_factory=list)
    grounding: dict | None = None
    markdown: str | None = None
    email_subject: str | None = None
    email_body: str | None = None
    approved: bool = False
    preview_id: str | None = None   # ties preview buttons to one version of the package
    busy: bool = False              # a long task is running for this chat
    errors: list[str] = field(default_factory=list)
    tracer: Tracer | None = None

    def __post_init__(self):
        self.tracer = self.tracer or Tracer(self.chat_id)

    def clear_plan(self):
        """Drop everything that depends on duration/audience (summary and concept map stay)."""
        self.plan = self.grounding = None
        self.resources, self.markdown, self.email_body, self.email_subject = [], None, None, None
        self.approved, self.preview_id = False, None
        if self.slides:
            self.stage = Stage.SLIDES_READY

    def reset_outputs(self):
        self.summary = self.concept_map = None
        self.clear_plan()

    def new_preview_id(self):
        self.preview_id = uuid.uuid4().hex[:8]


def _msgs(user: str) -> list[dict]:
    return [{"role": "system", "content": P.SYSTEM}, {"role": "user", "content": user}]


def _noop(_: str) -> None:
    pass


# ====================================================================== 1. ingest
def ingest(s: Session, path: str | Path, file_name: str | None = None) -> str:
    with s.tracer.step("ingest", file=file_name or Path(path).name):
        slides = parse_slides(path)  # raises SlideParseError with a user-friendly message
        s.slides = slides
        s.index = SlideIndex(slides)
        s.file_name = file_name or Path(path).name
        s.reset_outputs()
        s.errors.clear()
        s.stage = Stage.SLIDES_READY
    empty = sum(1 for x in slides if not x.text)
    words = sum(len(x.text.split()) for x in slides)
    note = f" ({empty} slides had no text — probably images)" if empty else ""
    return (f"Parsed '{s.file_name}': {len(slides)} slides, ~{words} words, "
            f"{len(s.index.chunks)} retrieval chunks{note}.")


# =================================================================== 2. summarize
def summarize(s: Session) -> dict:
    lang = P.lang_rule(s.params.language)
    with s.tracer.step("summarize"):
        parts = [llm.generate_json(_msgs(P.SUMMARIZE.format(slides=b, lang=lang)))
                 for b in slides_as_text(s.slides, max_chars=9000)]
        if len(parts) == 1:
            summ = parts[0]
        else:
            joined = "\n\n".join(json.dumps(p, ensure_ascii=False) for p in parts)
            summ = llm.generate_json(_msgs(P.MERGE_SUMMARIES.format(parts=joined, lang=lang)))
    summ.setdefault("summary", "")
    summ["key_points"] = [kp for kp in summ.get("key_points", []) if isinstance(kp, dict)]
    summ = _fix_all(summ, _slide_vocab(s))
    _backfill_slides(s, summ["key_points"], "point")
    s.summary = summ
    return summ


# ======================================================= vocabulary helpers
_GENERIC = set("""et al using use used model models data new based one two also like via first second
show shows given let say think get make many much well way may still often example examples slide""".split())


def lecture_keywords(s: Session, top: int = 150) -> set[str]:
    """Most frequent content words of the slides (+ concept names): the lecture's vocabulary."""
    from collections import Counter

    cnt = Counter(t for x in s.slides for t in tokenize(x.text) if t not in _GENERIC and not t.isdigit())
    kw = {w for w, _ in cnt.most_common(top)}
    for c in (s.concept_map or {}).get("concepts", []):
        kw |= {w for w in tokenize(c.get("name", "")) if w not in _GENERIC}
    return kw


def fix_spelling(text: str, vocab: set[str]) -> str:
    """Repair words the model misspelled w.r.t. the slides (e.g. 'RETRON' -> 'RETRO')."""
    import difflib

    def repl(m):
        w = m.group(0)
        lw = w.lower()
        # only repair acronym-style names (RETRON, RETR, REALN); normal words are left alone
        if len(lw) < 4 or lw in vocab or not lw.isalpha() or not w.isupper():
            return w
        hit = difflib.get_close_matches(lw, vocab, n=1, cutoff=0.85)
        if not hit:
            return w
        return hit[0].upper() if w.isupper() else (hit[0].title() if w[0].isupper() else hit[0])
    return re.sub(r"[A-Za-z]+", repl, text)


def _slide_vocab(s: Session) -> set[str]:
    return {t for x in s.slides for t in tokenize(x.text)}


def _fix_all(obj, vocab: set[str]):
    """Apply fix_spelling to every string inside a JSON-like structure."""
    if isinstance(obj, str):
        return fix_spelling(obj, vocab)
    if isinstance(obj, list):
        return [_fix_all(x, vocab) for x in obj]
    if isinstance(obj, dict):
        return {k: (_fix_all(v, vocab) if k != "slides" else v) for k, v in obj.items()}
    return obj


def _backfill_slides(s: Session, items: list[dict], *text_keys: str, k: int = 2):
    """Items the model left without slide references get them from BM25 retrieval over the slides."""
    for it in items:
        if not isinstance(it, dict):
            continue
        it["slides"] = _valid_slides(it.get("slides"), s.index.slide_numbers)
        if it["slides"]:
            continue
        query = " ".join(str(it.get(key, "")) for key in text_keys)
        hits = s.index.search(query, k=k)
        it["slides"] = sorted({c.slide for c, _ in hits})


def _slide_text(s: Session, numbers: list[int], max_chars: int = 1800) -> str:
    by = {x.number: x.text for x in s.slides}
    return "\n".join(f"[S{n}] {by.get(n, '')}" for n in numbers)[:max_chars]


def _anchor_concept_slides(s: Session, concepts: list[dict], limit: int = 8):
    """Keep only slides that really mention the concept's name (small models often cite wrong ranges)."""
    tokens = {x.number: set(tokenize(x.text)) for x in s.slides}
    for c in concepts:
        name = set(tokenize(str(c.get("name", ""))))
        cited = _valid_slides(c.get("slides"), s.index.slide_numbers)
        if not name:
            c["slides"] = cited
            continue
        mentions = [n for n in sorted(tokens) if name <= tokens[n]]
        c["slides"] = ([n for n in cited if n in mentions] or mentions)[:limit]


# ================================================================= 3. concept map
def concept_map(s: Session) -> dict:
    lang = P.lang_rule(s.params.language)
    titles = "; ".join(f"S{x.number}: {x.title}" for x in s.slides if x.title)[:3000]
    kps = "\n".join(f"- {k.get('point')} (slides {k.get('slides')})" for k in s.summary["key_points"])
    with s.tracer.step("concept_map"):
        cm = llm.generate_json(_msgs(P.CONCEPT_MAP.format(
            summary=s.summary["summary"], key_points=kps, titles=titles, lang=lang)))
    cm = _fix_all(cm, _slide_vocab(s))
    cm["concepts"] = [c for c in cm.get("concepts", []) if isinstance(c, dict) and c.get("name")]
    _anchor_concept_slides(s, cm["concepts"])
    _backfill_slides(s, cm["concepts"], "name", "description")
    cm.setdefault("lecture_title", s.slides[0].title or "Lecture")
    cm.setdefault("prerequisites", [])
    cm.setdefault("relations", [])
    s.concept_map = cm
    return cm


# =================================================================== 4. plan draft
def _retrieve_context(s: Session, max_chars: int = 5000) -> str:
    """Retrieve slide excerpts per concept (RAG) and merge, keeping slide order."""
    seen, picked = set(), []
    concepts = s.concept_map.get("concepts", [])
    budget = max(1, max_chars // max(1, len(concepts)))
    for c in concepts:
        q = f"{c.get('name', '')} {c.get('description', '')}"
        for chunk, _ in s.index.search(q, k=2):
            key = (chunk.slide, chunk.idx)
            if key not in seen:
                seen.add(key)
                picked.append(chunk)
    picked.sort(key=lambda c: (c.slide, c.idx))
    lines, used = [], 0
    for c in picked:
        line = f"[S{c.slide}] {c.text[:budget * 2]}"
        if used + len(line) > max_chars:
            break
        lines.append(line)
        used += len(line)
    return "\n".join(lines)


def plan_draft(s: Session) -> dict:
    p = s.params
    concepts = "\n".join(f"- {c.get('name')}: {c.get('description')} (slides {c.get('slides')})"
                         for c in s.concept_map.get("concepts", []))
    context = _retrieve_context(s)
    with s.tracer.step("plan_draft", context_chars=len(context)):
        plan = llm.generate_json(_msgs(P.PLAN.format(
            duration=p.duration, audience=p.audience, language=p.language, concepts=concepts,
            prereqs=", ".join(s.concept_map.get("prerequisites", [])), context=context,
            lang=P.lang_rule(p.language))), max_tokens=2500)
    s.plan = plan
    return plan


# ==================================================================== 5. research
def research(s: Session, k: int = 5, progress: Progress = _noop) -> list[dict]:
    title = s.concept_map.get("lecture_title", "")
    concept_names = [c.get("name", "") for c in s.concept_map.get("concepts", [])]
    audience = s.params.audience or "university students"
    with s.tracer.step("research.queries"):
        try:
            queries = llm.generate_json(_msgs(P.QUERIES.format(
                title=title, concepts=", ".join(concept_names), audience=audience, n=4,
                field=s.concept_map.get("field", "")))).get("queries", [])
        except Exception as e:
            s.tracer.event("research.queries", "warn", note=f"LLM query generation failed, using concepts ({e})")
            queries = []
        queries = [q for q in queries if isinstance(q, str) and q.strip()][:5] or \
            [f"{title} tutorial"] + [f"{c} explained" for c in concept_names[:3]]
        vocab, keywords = _slide_vocab(s), lecture_keywords(s)
        anchored = []
        for q in queries:
            q = fix_spelling(q, vocab)
            # anchor ambiguous queries in the lecture's field (e.g. "REALM demo" -> "... language model")
            if len(set(tokenize(q)) & keywords) < 2:
                q = f"{q} {s.concept_map.get('field', 'NLP language model')}"
            anchored.append(q)
        queries = anchored
    progress(f"🔎 Searching the web: {'; '.join(queries[:4])}")
    t0 = time.perf_counter()
    try:
        try:
            results, errs = web_search.multi_search(queries, per_query=5, keywords=keywords)
        except web_search.WebSearchError:
            results, errs = [], []
        if len(results) < 3:  # too few on-topic hits: broaden with title/concept queries
            backup = [f"{title} lecture notes", f"{title} tutorial"] + \
                     [f"{c} {s.concept_map.get('field', 'NLP')}" for c in concept_names[:2]]
            more, errs2 = web_search.multi_search(backup, per_query=5, keywords=keywords)
            seen = {r.url for r in results}
            results += [r for r in more if r.url not in seen]
            errs += errs2
            queries += backup
        s.tracer.event("research.search", "ok", time.perf_counter() - t0,
                       n_results=len(results), queries=queries, errors=errs[:5])
    except web_search.WebSearchError as e:
        s.tracer.event("research.search", "error", time.perf_counter() - t0, error=str(e))
        s.errors.append(f"Web search failed: {e}")
        s.resources = []
        return []

    listing = "\n".join(f"{i}. {r.title} — {r.url}\n   {r.snippet[:200]}" for i, r in enumerate(results))
    chosen = []
    with s.tracer.step("research.select"):
        try:
            sel = llm.generate_json(_msgs(P.SELECT_RESOURCES.format(
                title=title, concepts=", ".join(concept_names), audience=audience, results=listing,
                k=min(k, len(results)), lang=P.lang_rule(s.params.language))))
            for item in sel.get("selected", []):
                try:
                    idx = int(item.get("index"))
                except (TypeError, ValueError):
                    continue
                if 0 <= idx < len(results) and idx not in [c["_idx"] for c in chosen]:
                    r = results[idx]  # URL always comes from the search engine, never from the LLM
                    chosen.append({"_idx": idx, "title": r.title, "url": r.url, "provider": r.provider,
                                   "concept": item.get("related_concept", ""),
                                   "why": item.get("why", "") or r.snippet})
        except Exception as e:
            s.tracer.event("research.select", "warn", note=f"LLM selection failed, using top results ({e})")
    # guarantee >= 3 resources when the search found them
    for i, r in enumerate(results):
        if len(chosen) >= 3:
            break
        if i not in [c["_idx"] for c in chosen]:
            chosen.append({"_idx": i, "title": r.title, "url": r.url, "provider": r.provider,
                           "concept": "", "why": f"Search snippet: {r.snippet[:160]}"})
    for n, c in enumerate(chosen, start=1):
        c["id"] = f"W{n}"
        c.pop("_idx", None)
    s.resources = chosen
    return chosen


# ===================================================================== 6. revise
def _valid_slides(raw, valid: set[int]) -> list[int]:
    out = []
    for x in raw or []:
        try:
            n = int(str(x).lstrip("Ss"))
        except ValueError:
            continue
        if n in valid and n not in out:
            out.append(n)
    return out


def _as_int(x, default=0) -> int:
    try:
        return max(0, int(round(float(str(x).split()[0]))))
    except (ValueError, IndexError):
        return default


def check_plan(plan: dict, duration: int, valid: set[int]) -> tuple[dict, list[str]]:
    """Deterministic validation + repair. Returns (fixed_plan, issues_found)."""
    issues = []
    items = [it for it in plan.get("plan", []) if isinstance(it, dict)]
    if not items:
        issues.append("plan has no timed items")
    for it in items:
        it["minutes"] = _as_int(it.get("minutes"), 5) or 1
        before = it.get("slides") or []
        it["slides"] = _valid_slides(before, valid)
        if len(it["slides"]) < len(before):
            issues.append(f"[auto-fixed] '{it.get('activity')}' cited non-existent slides {before}")
    total = sum(it["minutes"] for it in items)
    if items and total != duration:
        issues.append(f"[auto-fixed] timed items added up to {total} min; rescaled to exactly {duration} min")
        # proportional rescale, then fix rounding on the longest item
        for it in items:
            it["minutes"] = max(1, round(it["minutes"] * duration / total))
        diff = duration - sum(it["minutes"] for it in items)
        longest = max(items, key=lambda x: x["minutes"])
        longest["minutes"] = max(1, longest["minutes"] + diff)
    clock = 0
    for it in items:
        it["start"], it["end"] = clock, clock + it["minutes"]
        clock = it["end"]
    plan["plan"] = items

    objs = [o for o in plan.get("learning_objectives", []) if isinstance(o, str) and o.strip()]
    if len(objs) < 2:
        issues.append("fewer than 2 learning objectives")
    plan["learning_objectives"] = objs
    exs = [e for e in plan.get("exercises", []) if isinstance(e, dict) and e.get("instructions")]
    if not exs:
        issues.append("no exercise with instructions")
    for e in exs:
        e["slides"] = _valid_slides(e.get("slides"), valid)
        e["minutes"] = _as_int(e.get("minutes"), 10)
        if not e.get("expected_answer"):
            issues.append(f"exercise '{e.get('title')}' has no expected answer")
    plan["exercises"] = exs
    if not any(it.get("type") == "exercise" for it in items) and exs:
        issues.append("timed plan does not schedule the exercise")
    if items and items[-1].get("type") != "recap":
        issues.append("plan does not end with a recap")
    lecture_run = 0
    for it in items:
        lecture_run = lecture_run + it["minutes"] if it.get("type") == "lecture" else 0
        if lecture_run > 25:
            issues.append("more than 25 consecutive minutes of pure lecturing")
            break
    if not plan.get("title"):
        issues.append("missing title")
    return plan, issues


def revise(s: Session) -> dict:
    p, valid = s.params, s.index.slide_numbers
    plan, issues = check_plan(s.plan, p.duration, valid)
    s.tracer.event("revise.auto_checks", "ok" if not issues else "warn", note="; ".join(issues)[:300])
    titles = "; ".join(f"S{x.number}: {x.title}" for x in s.slides if x.title)[:2500]
    try:
        with s.tracer.step("revise.llm"):
            revised = llm.generate_json(_msgs(P.REVISE.format(
                duration=p.duration, audience=p.audience, language=p.language, titles=titles,
                plan=json.dumps(plan, ensure_ascii=False, indent=1),
                auto_issues="\n".join(f"- {i}" for i in issues) or "- none",
                lang=P.lang_rule(p.language))), max_tokens=3000)
        if not revised.get("plan"):
            raise ValueError("revised plan is empty")
        revised, issues2 = check_plan(revised, p.duration, valid)
        # keep the revision only if it is not worse than the draft
        if len(issues2) <= len(issues):
            plan, remaining = revised, issues2
        else:
            remaining = issues
            plan.setdefault("review_notes", []).append("LLM revision rejected (more issues than draft).")
    except Exception as e:
        s.tracer.event("revise.llm", "warn", note=f"revision skipped: {e}")
        remaining = issues
    remaining = [i for i in remaining if not i.startswith("[auto-fixed]")]
    plan.setdefault("review_notes", [])
    plan["auto_issues_before"] = issues
    plan["auto_issues_after"] = remaining
    # carry forward simple fields if the reviser dropped them
    for key in ("examples", "recap", "homework", "title"):
        if not plan.get(key) and s.plan.get(key):
            plan[key] = s.plan[key]
    s.plan = plan
    return plan


# ============================================================ 6b. targeted repairs
def _lecture_runs(items: list[dict], limit: int = 25) -> int | None:
    """Index of the first item at which consecutive pure-lecture minutes exceed `limit`."""
    run = 0
    for i, it in enumerate(items):
        run = run + it["minutes"] if it.get("type") == "lecture" else 0
        if run > limit:
            return i
    return None


def improve_activities(s: Session, max_checks: int = 2) -> None:
    """Agentic repair loop for what small models often get wrong:
    (a) long lecture stretches -> insert short LLM-written concept checks,
    (b) vague exercises -> rewrite with concrete inputs and an exact answer (grounded in the cited slides)."""
    p, plan = s.params, s.plan
    lang = P.lang_rule(p.language)
    items = plan.get("plan", [])
    inserted = 0
    while inserted < max_checks and (i := _lecture_runs(items)) is not None:
        target = items[i - 1] if i > 0 and items[i - 1].get("type") == "lecture" else items[i]
        donor = max((it for it in items if it.get("type") == "lecture"), key=lambda x: x["minutes"])
        if donor["minutes"] < 9:
            break
        ctx = _slide_text(s, target.get("slides", []))
        try:
            with s.tracer.step("repair.concept_check", after=target.get("activity")):
                qa = llm.generate_json(_msgs(P.CONCEPT_CHECK.format(
                    activity=target.get("activity"), content=target.get("content"), context=ctx, lang=lang)))
            question, answer = qa["question"], qa.get("answer", "")
        except Exception:
            question = f"In pairs: explain in your own words the key idea of '{target.get('activity')}'."
            answer = str(target.get("content", ""))
        donor["minutes"] -= 4
        check = {"minutes": 4, "activity": f"Concept check: {target.get('activity')}", "type": "exercise",
                 "content": f"Think-pair-share: {question} (Answer: {answer})", "slides": target.get("slides", [])}
        items.insert(items.index(target) + 1, check)
        inserted += 1
    clock = 0
    for it in items:
        it["start"], it["end"] = clock, clock + it["minutes"]
        clock = it["end"]
    if inserted:
        plan.setdefault("review_notes", []).append(
            f"Inserted {inserted} short concept-check activit{'y' if inserted == 1 else 'ies'} to break up long lecture blocks.")

    for e in plan.get("exercises", [])[:2]:
        sl = e.get("slides") or []
        if not sl:
            _backfill_slides(s, [e], "title", "instructions")
            sl = e["slides"]
        vocab = _slide_vocab(s)
        for attempt in range(2):  # retry once if the rewrite is still vague or off-topic
            if _is_concrete(e) and _is_on_topic(e, vocab):
                break
            try:
                with s.tracer.step("repair.exercise", title=e.get("title"), attempt=attempt + 1):
                    new = llm.generate_json(_msgs(P.REFINE_EXERCISE.format(
                        minutes=e.get("minutes") or 10, audience=p.audience, title=e.get("title"),
                        instructions=e.get("instructions"), expected=e.get("expected_answer"),
                        context=_slide_text(s, sl[:6]), lang=lang)),
                        temperature=0.2 + 0.3 * attempt, max_tokens=900)
                if new.get("instructions") and new.get("expected_answer"):
                    e.update({k: new[k] for k in ("title", "instructions", "expected_answer") if new.get(k)})
            except Exception as ex:
                s.tracer.event("repair.exercise", "warn", note=f"kept draft exercise ({ex})")
    _finalize_exercises(s, plan)
    plan["auto_issues_after"] = [i for i in plan.get("auto_issues_after", [])
                                 if "consecutive minutes" not in i or _lecture_runs(items) is not None]
    s.plan = _fix_all(plan, _slide_vocab(s))


# ================================================================== 7. grounding
def grounding_check(s: Session, threshold: float = 0.12) -> dict:
    """For each cited slide reference, measure lexical support of the claim by the slide.

    support = |content tokens ∩ cited slide tokens| / |content tokens|
    >= threshold -> 'slides' (grounded), < threshold -> 'weak', no citation -> 'general'.
    """
    slide_tok = {x.number: set(tokenize(x.text)) for x in s.slides}
    rows, counts = [], {"slides": 0, "weak": 0, "general": 0}
    items = [("plan", it.get("activity", ""), it.get("content", ""), it.get("slides", []))
             for it in s.plan.get("plan", [])]
    items += [("exercise", e.get("title", ""), e.get("instructions", ""), e.get("slides", []))
              for e in s.plan.get("exercises", [])]
    for kind, name, text, sl in items:
        toks = set(tokenize(f"{name} {text}"))
        if not sl:
            label, score = "general", 0.0
        else:
            support = set().union(*(slide_tok.get(n, set()) for n in sl))
            score = len(toks & support) / max(1, len(toks))
            label = "slides" if score >= threshold else "weak"
        counts[label] += 1
        rows.append({"kind": kind, "name": name, "slides": sl, "support": round(score, 2), "label": label})
    total = max(1, len(rows))
    g = {"rows": rows, "counts": counts, "grounded_ratio": round(counts["slides"] / total, 2),
         "n_web_resources": len(s.resources)}
    s.grounding = g
    s.tracer.event("grounding", "ok", note=f"{counts['slides']}/{len(rows)} items grounded in slides, "
                                           f"{counts['weak']} weak, {counts['general']} general")
    return g


# ===================================================================== 8. render
def _fmt_slides(sl: list[int]) -> str:
    """[21,22,23,24,30] -> 'S21–S24, S30'."""
    nums, parts = sorted(set(sl)), []
    i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        parts.append(f"S{nums[i]}" if i == j else f"S{nums[i]}–S{nums[j]}")
        i = j + 1
    return ", ".join(parts)


def _is_concrete(ex: dict) -> bool:
    """An exercise is concrete if its task contains actual inputs (numbers or quoted text)."""
    txt = str(ex.get("instructions", ""))
    has_data = re.search(r"[\[=]|['\"][^'\"]{3,}['\"]", txt)
    if re.search(r"\b(provided|following)\b", txt, re.I) and not has_data:
        return False  # refers to data that was never written out
    return len(re.findall(r"\d", txt)) >= 3 or len(re.findall(r"['\"][^'\"]{3,}['\"]", txt)) >= 2


def _is_on_topic(ex: dict, vocab: set[str]) -> bool:
    """Quoted input data must mostly use the lecture's own words (no chemistry in a retrieval class)."""
    quoted = re.findall(r"(?<!\w)['\"]([^'\"]{3,})['\"](?!\w)", str(ex.get("instructions", "")))
    toks = [t for q in quoted for t in tokenize(q) if not t.isdigit()]
    return not toks or sum(t in vocab for t in toks) / len(toks) >= 0.5


_MATCH_TEXT = {
    "en": ("Match the concepts to the descriptions",
           "Match each concept to its description and justify one of your choices in one sentence.",
           "Concepts", "Descriptions"),
    "hy": ("Համապատասխանեցրեք հասկացությունները նկարագրություններին",
           "Յուրաքանչյուր հասկացություն համապատասխանեցրեք իր նկարագրությանը և մեկ նախադասությամբ "
           "հիմնավորեք ընտրություններից մեկը։", "Հասկացություններ", "Նկարագրություններ"),
}


def _matching_exercise(s: Session, minutes: int) -> dict | None:
    """Fallback built by code from the concept map, so the inputs exist and the answer key matches them."""
    concepts = [c for c in s.concept_map.get("concepts", []) if c.get("name") and c.get("description")][:4]
    if len(concepts) < 3:
        return None
    lang = s.params.language.lower()
    keys = ["hy", "en"] if lang.startswith("bilingual") else ["hy" if lang == "armenian" else "en"]
    title, task, c_label, d_label = (" / ".join(_MATCH_TEXT[k][i] for k in keys) for i in range(4))
    order = list(range(1, len(concepts))) + [0]  # rotate so no description sits next to its concept
    names, lines, key = [c["name"] for c in concepts], [], {}
    for letter, i in zip("ABCD", order):
        text = str(concepts[i]["description"])
        for name in sorted(names, key=len, reverse=True):
            text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", "___", text, flags=re.I)
        lines.append(f"{letter}) '{text}'")
        key[concepts[i]["name"]] = letter
    return {"title": title, "minutes": minutes or 10,
            "instructions": f"{task} {c_label}: {', '.join(repr(n) for n in names)}. {d_label}: {'; '.join(lines)}",
            "expected_answer": "; ".join(f"{n} → {key[n]}" for n in names),
            "slides": sorted({n for c in concepts for n in c.get("slides", [])})}


def _finalize_exercises(s: Session, plan: dict):
    """Never ship an exercise that cannot be solved: keep the good ones, otherwise use the fallback."""
    vocab = _slide_vocab(s)
    exs = plan.get("exercises", [])
    good = [e for e in exs if _is_concrete(e) and _is_on_topic(e, vocab)]
    if len(good) < len(exs):
        plan.setdefault("review_notes", []).append(
            f"Removed {len(exs) - len(good)} exercise(s) with missing or off-topic inputs.")
    if not good:
        fallback = _matching_exercise(s, exs[0].get("minutes", 10) if exs else 10)
        if fallback:
            good = [fallback]
            plan.setdefault("review_notes", []).append("Added a matching exercise built from the concept map.")
        else:
            plan.setdefault("auto_issues_after", []).append("no solvable exercise could be produced")
    plan["exercises"] = good
    # the timed block must describe the exercise that is actually in the package
    block = next((it for it in plan.get("plan", []) if it.get("type") == "exercise"
                  and not str(it.get("activity", "")).startswith("Concept check")), None)
    if block and good:
        e = good[0]
        block.update(activity=f"Exercise: {e.get('title')}", slides=e.get("slides", []),
                     content="Students solve Exercise 1 (see Exercises), then compare answers.")
        e["minutes"] = block["minutes"]


def _clock(m: int) -> str:
    return f"{m // 60:d}:{m % 60:02d}"


def render_markdown(s: Session) -> str:
    p, plan, cm = s.params, s.plan, s.concept_map
    label = {r["name"]: r for r in (s.grounding or {}).get("rows", [])}
    src = lambda name, sl: {"slides": f"📑 {_fmt_slides(sl)}", "weak": f"⚠️ {_fmt_slides(sl)} (weak)",
                            "general": "🧠 general"}.get(label.get(name, {}).get("label"), "")
    L = [f"# {plan.get('title') or cm.get('lecture_title')}", "",
         f"**Audience:** {p.audience}  ",
         f"**Duration:** {p.duration} minutes  ",
         f"**Language:** {p.language}  ",
         f"**Source slides:** {s.file_name} ({len(s.slides)} slides)  ",
         f"**Generated:** {time.strftime('%Y-%m-%d %H:%M')} by AUA NLP Teaching Assistant Bot", "",
         "Source legend: 📑 S<n> = grounded in slide n · W<n> = web resource · 🧠 general = teacher's own "
         "knowledge, not in slides · ⚠️ weak = cited slide only weakly supports the text", "",
         "## Lecture summary", "", s.summary.get("summary", ""), ""]
    for kp in s.summary.get("key_points", []):
        L.append(f"- {kp.get('point')} [{_fmt_slides(_valid_slides(kp.get('slides'), s.index.slide_numbers))}]")
    L += ["", "## Learning objectives", ""]
    L += [f"{i}. {o}" for i, o in enumerate(plan.get("learning_objectives", []), 1)]
    L += ["", "## Concept map", "", "| Concept | Description | Slides |", "|---|---|---|"]
    for c in cm.get("concepts", []):
        L.append(f"| {c.get('name')} | {c.get('description')} | {_fmt_slides(c.get('slides', []))} |")
    if cm.get("relations"):
        L += ["", "Relations: " + "; ".join(f"{r.get('from')} → *{r.get('type')}* → {r.get('to')}"
                                            for r in cm["relations"] if isinstance(r, dict))]
    L += ["", "**Prerequisites:** " + (", ".join(cm.get("prerequisites", [])) or "—"), "",
          "## Timed plan", "", "| Time | Min | Activity | Type | What happens | Source |",
          "|---|---|---|---|---|---|"]
    for it in plan.get("plan", []):
        content = str(it.get("content", "")).replace("|", "/").replace("\n", " ")
        L.append(f"| {_clock(it['start'])}–{_clock(it['end'])} | {it['minutes']} | {it.get('activity')} | "
                 f"{it.get('type', '')} | {content} | {src(it.get('activity', ''), it.get('slides', []))} |")
    L += ["", "## Exercises", ""]
    for i, e in enumerate(plan.get("exercises", []), 1):
        L += [f"### Exercise {i}: {e.get('title')} ({e.get('minutes')} min) {src(e.get('title', ''), e.get('slides', []))}",
              "", f"**Task:** {e.get('instructions')}", "", f"**Expected answer:** {e.get('expected_answer', '—')}", ""]
    if plan.get("examples"):
        L += ["## Worked examples", ""]
        L += [f"- **{x.get('concept')}:** {x.get('example')}" for x in plan["examples"] if isinstance(x, dict)]
        L.append("")
    L += ["## Recap", "", str(plan.get("recap", "")), ""]
    if plan.get("homework"):
        L += ["## Homework / follow-up", "", str(plan["homework"]), ""]
    L += ["## Supporting resources", ""]
    if s.resources:
        for r in s.resources:
            concept = f" *({r['concept']})*" if r.get("concept") else ""
            L.append(f"- **[{r['id']}] [{r['title']}]({r['url']})**{concept} — {r['why']}")
    else:
        L.append("_Web search was unavailable for this run; no external resources were added._")
    g = s.grounding or {}
    if g:
        c = g["counts"]
        L += ["", "## Grounding report", "",
              f"{c['slides']} of {sum(c.values())} plan items/exercises are supported by the cited slides "
              f"(lexical support ≥ 0.12), {c['weak']} weakly supported, {c['general']} from general knowledge. "
              f"{g['n_web_resources']} external resources were verified as reachable.", "",
              "| Item | Cited slides | Support | Label |", "|---|---|---|---|"]
        L += [f"| {r['name']} | {_fmt_slides(r['slides']) or '—'} | {r['support']} | {r['label']} |" for r in g["rows"]]
    notes = plan.get("review_notes") or []
    if notes or plan.get("auto_issues_before"):
        L += ["", "## Revision log", ""]
        L += [f"- Auto-check on draft: {i}" for i in plan.get("auto_issues_before", [])]
        L += [f"- Reviewer note: {n}" for n in notes if isinstance(n, str)]
        L += [f"- Still open: {i}" for i in plan.get("auto_issues_after", [])] or \
             ["- Final automatic checks: all passed (timing = requested duration, valid slide refs, "
              "exercise with answer, recap)."]
    return "\n".join(L).strip() + "\n"


def draft_email(s: Session) -> tuple[str, str]:
    p, plan = s.params, s.plan
    title = plan.get("title") or s.concept_map.get("lecture_title")
    subject = f"Teaching package: {title} ({p.duration} min)"
    with s.tracer.step("email_draft"):
        try:
            body = llm.generate(_msgs(P.EMAIL.format(
                title=title, audience=p.audience, duration=p.duration, language=p.language,
                objectives="; ".join(plan.get("learning_objectives", [])))), temperature=0.4, max_tokens=400)
            body = re.sub(r"^\s*subject:.*\n", "", body, flags=re.I).strip()
            if len(body) < 40:
                raise ValueError("email body too short")
        except Exception as e:
            s.tracer.event("email_draft", "warn", note=f"fallback template ({e})")
            body = (f"Dear colleague,\n\nPlease find below the teaching package for \"{title}\" "
                    f"({p.duration} minutes, audience: {p.audience}). It contains learning objectives, a timed "
                    f"plan, exercises with expected answers, and {len(s.resources)} supporting web resources.\n\n"
                    f"Best regards,\nAUA NLP Teaching Assistant Bot")
    s.email_subject, s.email_body = subject, body
    return subject, body


# ============================================================ public workflows
def ensure_analysis(s: Session, progress: Progress = _noop):
    if s.summary is None:
        progress("📖 Reading and summarizing slides…")
        summarize(s)
    if s.concept_map is None:
        progress("🧩 Building concept map…")
        concept_map(s)


def run_plan(s: Session, progress: Progress = _noop) -> str:
    """Full workflow up to PREVIEW. Returns the Markdown package."""
    if not s.slides:
        raise RuntimeError("No slides uploaded yet.")
    missing = s.params.missing()
    if missing:
        raise RuntimeError(f"Missing parameters: {', '.join(missing)}")
    s.clear_plan()  # a failed run must not leave an old or half-built package sendable
    s.stage = Stage.RUNNING
    s.errors.clear()
    s.tracer.run_id = time.strftime("%Y%m%d-%H%M%S")
    try:
        ensure_analysis(s, progress)
        progress("🗓️ Drafting the timed teaching plan…")
        plan_draft(s)
        progress("🌐 Researching supporting material…")
        research(s, progress=progress)
        if not s.resources:
            progress("⚠️ Web search failed — continuing without external links.")
        progress("🔍 Reviewing & revising the plan…")
        revise(s)
        progress("🛠️ Adding concept checks and making exercises concrete…")
        improve_activities(s)
        grounding_check(s)
        progress("✉️ Preparing preview…")
        s.markdown = render_markdown(s)
        draft_email(s)
        s.new_preview_id()
        s.stage = Stage.PREVIEW
        s.tracer.event("done", note=f"total {s.tracer.total_seconds()}s")
        return s.markdown
    except Exception as e:
        s.stage = Stage.ERROR
        s.errors.append(f"{e.__class__.__name__}: {e}")
        log.exception("plan workflow failed")
        raise


def run_research_only(s: Session, progress: Progress = _noop) -> list[dict]:
    if not s.slides:
        raise RuntimeError("No slides uploaded yet.")
    ensure_analysis(s, progress)
    return research(s, progress=progress)


def approve(s: Session):
    if s.stage not in (Stage.PREVIEW, Stage.APPROVED) or not s.markdown:
        raise RuntimeError("Nothing to approve — run /plan first.")
    s.approved = True
    s.stage = Stage.APPROVED
    s.tracer.event("approved")


def to_html(markdown_text: str) -> str:
    import markdown as mdlib

    body = mdlib.markdown(markdown_text, extensions=["tables"])
    css = ("body{font-family:sans-serif;max-width:900px;margin:auto}"
           "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px}")
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{body}</body></html>"


def send(s: Session) -> str:
    if not s.markdown:
        raise RuntimeError("No report yet — run /plan first.")
    if not s.approved:
        raise RuntimeError("The preview has not been approved yet. Press ✅ Approve on the preview first.")
    if not is_valid_email(s.params.email):
        raise EmailError("No valid recipient email. Set one with /email you@example.com")
    md = s.markdown.encode("utf-8")
    attachments = [("teaching_package.md", md, "text/markdown")]
    try:
        attachments.append(("teaching_package.html", to_html(s.markdown).encode("utf-8"), "text/html"))
    except ImportError:
        pass
    body = f"{s.email_body}\n\n{'-' * 60}\n\n{s.markdown}"
    with s.tracer.step("email_send", to=s.params.email):
        status = send_email(s.params.email, s.email_subject, body, attachments, confirmed=True)
    s.stage = Stage.SENT
    return status
