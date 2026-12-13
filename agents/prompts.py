"""All prompts in one place.

Design notes
* Every step asks for JSON with a fixed schema -> parseable, checkable, and
  small 7B-class local models follow it reliably when an example is given.
* Slide text is always passed with [S<n>] tags and the model is asked to keep
  slide numbers next to every claim -> grounding can be checked in code.
* The model never writes URLs (see tools/web_search.py).
* JSON keys stay in English; human-readable values use the requested language.
"""

SYSTEM = (
    "You are an experienced university teaching assistant at the American University of Armenia. "
    "You help instructors turn lecture slides into practical, realistic lesson plans. "
    "You are precise, you do not invent facts that are not in the provided material, "
    "and you always answer in the exact JSON format requested."
)


def lang_rule(language: str) -> str:
    if language.lower().startswith(("bilingual", "armenian+english", "hy+en")):
        return ("Write every human-readable value in BOTH Armenian and English: Armenian first, "
                "then the English version in parentheses. Keep JSON keys in English.")
    return (f"Write every human-readable value in {language}. Keep JSON keys in English. "
            "Keep technical terms (model names, formulas) in their usual form.")


SUMMARIZE = """Below are lecture slides. Each slide starts with its tag [S<number>].

{slides}

Task: summarize this part of the lecture.
Return ONLY JSON:
{{"summary": "3-5 sentence summary",
  "key_points": [{{"point": "short statement", "slides": [<slide numbers>]}}]}}
Use only information from the slides. State advantages, costs and trade-offs only if a slide states them,
and never reverse them. Give 4-8 key points. {lang}"""

MERGE_SUMMARIES = """These are summaries of consecutive parts of one lecture:

{parts}

Merge them into one coherent summary of the whole lecture.
Return ONLY JSON:
{{"summary": "4-6 sentence summary", "key_points": [{{"point": "...", "slides": [<numbers>]}}]}}
Keep the slide numbers. Do not add or reverse any claim about cost, speed or quality. At most 10 key points. {lang}"""

CONCEPT_MAP = """Lecture summary:
{summary}

Key points (with slide numbers):
{key_points}

Slide titles:
{titles}

Task: build a concept map for teaching this lecture.
Return ONLY JSON:
{{"lecture_title": "short title for the lecture",
  "field": "the academic field and subfield in 2-5 words, e.g. 'NLP retrieval-augmented generation'",
  "concepts": [{{"name": "concept", "description": "one sentence", "slides": [<numbers>]}}],
  "prerequisites": ["what students must already know"],
  "relations": [{{"from": "concept A", "to": "concept B", "type": "is part of | requires | example of | contrasts with"}}]}}
5-10 concepts, 2-6 prerequisites. Only use slide numbers that exist.
Copy names of methods/models EXACTLY as spelled on the slides (e.g. RETRO, REALM, BM25). {lang}"""

PLAN = """You are planning ONE class session.

Session parameters:
- Duration: {duration} minutes (the timed plan MUST add up to exactly {duration} minutes)
- Audience: {audience}
- Output language: {language}

Concept map:
{concepts}

Prerequisites: {prereqs}

Most relevant slide excerpts (cite them as [S<n>]):
{context}

Return ONLY JSON with this schema:
{{"title": "session title",
  "learning_objectives": ["By the end, students can ... (measurable verb: explain, compute, compare, implement)"],
  "plan": [{{"minutes": <int>, "activity": "descriptive name of THIS block, e.g. 'Sparse vs dense retrieval' (never just 'lecture')", "type": "intro|lecture|example|exercise|discussion|recap",
            "content": "what the teacher does / says, 1-3 sentences", "slides": [<slide numbers used>]}}],
  "exercises": [{{"title": "...", "instructions": "concrete task with the actual data students work on (e.g. a 3-document toy corpus and a query)", "expected_answer": "the specific correct answer or result, with numbers if the task has numbers",
                 "minutes": <int>, "slides": [<numbers>]}}],
  "examples": [{{"concept": "...", "example": "concrete worked example"}}],
  "recap": "2-3 sentence recap",
  "homework": "optional short follow-up task"}}

Rules:
- 3-5 learning objectives, appropriate for the audience.
- Start with a short intro/hook, end with a recap block.
- Include at least one active exercise; every 15-20 minutes of lecture should be followed by an activity.
- Exercises must be self-contained and solvable in class: give the concrete inputs, and an expected answer
  that is specific enough for a TA to grade (not "students will understand X").
- Be realistic: do not try to cover more than fits in {duration} minutes; it is fine to skip minor slides.
- Every plan item that uses slide content must list its slide numbers.
- {lang}"""

QUERIES = """Lecture: {title}
Main concepts: {concepts}
Audience: {audience}

Field: {field}

Propose {n} short web search queries (in English, 3-7 words each) that would find high-quality supporting
teaching resources: tutorials, documentation, original papers, lecture notes, interactive demos, videos.
Spell model/method names exactly as in the concept list, and include the field words in each query so the
search engine does not return unrelated meanings (e.g. "RETRO retrieval language model" not "RETRO").
Return ONLY JSON: {{"queries": ["...", "..."]}}"""

SELECT_RESOURCES = """Lecture: {title}
Concepts: {concepts}
Audience: {audience}

Search results (numbered). You may ONLY choose from these; do not invent links:
{results}

Choose up to {k} useful resources for preparing or extending this lecture. Prefer authoritative sources
(original papers, official docs, universities, well-known tutorials) and variety (paper, tutorial, demo, video).
SKIP any result that is about a different topic that only shares a word with the lecture
(e.g. biology, TV shows, robotics) — it is better to return fewer resources than an off-topic one.
Return ONLY JSON: {{"selected": [{{"index": <number from the list>, "related_concept": "...",
"why": "one-sentence justification of how it helps teach the concept"}}]}}
{lang}"""

REVISE = """You are a strict reviewer of lesson plans.

Session: {duration} minutes, audience: {audience}, language: {language}.
Slide titles available: {titles}

Draft plan (JSON):
{plan}

Automatic checks already found these problems:
{auto_issues}

Review the plan for: (1) realistic timing for this audience, (2) clear, measurable objectives,
(3) at least one well-specified exercise with an expected answer, (4) claims grounded in the slides
(content must match cited slides; remove unsupported claims), (5) logical order and a final recap.
Fix all problems and return the COMPLETE improved plan in the SAME JSON schema, plus a field
"review_notes": ["what you changed and why"].
Return ONLY JSON. {lang}"""

CONCEPT_CHECK = """Students have just listened to this part of a lecture:
"{activity}: {content}"
Relevant slide text:
{context}

Write ONE short in-class concept-check question (think-pair-share, answerable in 3-4 minutes without a
computer) that tests understanding of exactly this part, with its correct answer.
Return ONLY JSON: {{"question": "...", "answer": "specific correct answer"}}
{lang}"""

REFINE_EXERCISE = """Here is a draft in-class exercise for a {minutes}-minute slot ({audience}):
Title: {title}
Task: {instructions}
Expected answer: {expected}

Slide text it is based on:
{context}

Rewrite it so a student can solve it ON PAPER in {minutes} minutes and a TA can grade it:
- give the concrete inputs inside the task (e.g. a 3-document toy corpus and a query, small vectors, or a
  specific scenario with numbers),
- the expected answer must be the specific correct result (exact ranking, numbers, or a 1-3 sentence answer),
- for numeric exercises, state the scoring formula, calculate from the provided inputs, use enough precision to
  avoid changing the ranking, and check the arithmetic before returning it (for IDF, a term in every document
  has df=N and therefore log10(N/N)=0),
- stay faithful to the slide text.

FORMAT EXAMPLE (different topic, do not copy):
{{"title": "Rank documents with TF-IDF",
  "instructions": "Corpus: d1='cats eat fish', d2='dogs eat meat', d3='cats chase dogs'. Query: 'cats fish'. Use raw term count for TF, IDF(t)=log10(3/df(t)), and score(document,query)=sum over query terms of TF(t,document)×IDF(t). Compute each document score and rank them.",
  "expected_answer": "df(cats)=2, so IDF(cats)=log10(3/2)≈0.1761. df(fish)=1, so IDF(fish)=log10(3)≈0.4771. Scores: d1=1×0.1761+1×0.4771≈0.6532; d2=0; d3=1×0.1761≈0.1761. Ranking: d1 > d3 > d2."}}

The inputs MUST be written out in "instructions" (never say "the following dataset" without giving it).
The inputs must be about THIS lecture's topic (reuse terms from the slide text, e.g. retrieval, queries,
documents, models named on the slides) — never switch to another domain such as chemistry or cooking.
Work the answer out step by step before writing "expected_answer" so that it is correct.
Return ONLY JSON: {{"title": "...", "instructions": "...", "expected_answer": "..."}}
{lang}"""

EMAIL = """Write a short, professional email body (no subject line) to the recipient who will teach this session.
It must: greet politely, state the session title, audience and duration, summarize the plan in 2-3 sentences,
mention that the full teaching package (objectives, timed plan, exercises, resources) is below/attached,
and close politely, signed as "AUA NLP Teaching Assistant Bot".
Session title: {title}
Audience: {audience}
Duration: {duration} minutes
Objectives: {objectives}
Write it in {language}. Return only the email body text, max 150 words."""
