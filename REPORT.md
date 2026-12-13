# Design Report: Agentic Telegram Teaching Assistant

*AUA DS 233 NLP, bonus homework. Author: Robert Shakhnazarian. December 2026.*

## 1. Problem and overview
The bot turns lecture slides into a teaching package that an instructor can use. The package has a summary,
a concept map, measurable learning objectives, a timed plan, concrete exercises with expected answers,
checked web resources with justifications, a grounding report and a professional email. The email is sent
only after the user approves a preview in Telegram. Everything runs on a **local LLM** (llama.cpp on a MacBook).
The design favors **clear, debuggable behavior** over large frameworks. The agent is an explicit finite-state
machine of plain Python functions, every step is traced, and every LLM output is checked by code.

## 2. Architecture
```
Telegram Bot API ─► bot.py (commands, parameter dialog, preview with inline buttons)
                       │  Session per chat: IDLE → SLIDES_READY → RUNNING → PREVIEW → APPROVED → SENT (+ERROR)
                       ▼
                agents/orchestrator.py ── llm_backend.generate()/generate_json() ─► llama.cpp | vLLM
                  │ 1 ingest       → tools/slides.py: parse PDF/PPTX, chunk, BM25 index
                  │ 2 summarize    → LLM map-reduce over slide batches with [S#] tags
                  │ 3 concept_map  → LLM; spelling repair; cited slides must mention the concept
                  │ 4 plan_draft   → retrieval per concept (RAG) + LLM
                  │ 5 research     → LLM writes queries → tools/web_search.py → relevance filter → LLM picks by index
                  │ 6 revise       → code checks (timing, slide refs, exercise, recap) + LLM critic/rewriter
                  │ 6b repair      → LLM concept checks; LLM rewrites weak exercises; code-built fallback exercise
                  │ 7 grounding    → code: lexical support of every item by its cited slides
                  │ 8 render/email → Markdown package + LLM email body → PREVIEW
                  └ send           → tools/email.py, only after explicit approval
                  every step → tools/logger.py (JSONL trace, /status, dashboard.py)
```
**Why a state machine and not a free ReAct loop?** The task always runs in the same order. With a 7B model,
a free tool-calling loop often calls tools in a bad order or loops forever. A fixed pipeline keeps the
"agentic" parts where they add value:
- the model writes its own search queries,
- it chooses which results to keep,
- it critiques and rewrites its own plan,
- targeted repair calls fire only when code detects a problem.

Control flow stays deterministic, so each failure can be traced to one step in `/status` or the trace dashboard.
LLM work runs in `asyncio.to_thread`, so the bot stays responsive, and progress messages are posted back from
the worker thread.

## 3. Model choice and backend
**Submitted system:** `llama-server` (llama.cpp via Homebrew, Metal) on a MacBook Air (Apple Silicon,
16 GB RAM), started with `bash scripts/start_llm.sh`.

| | Submitted: llama.cpp | Supported alternative: vLLM (GPU) |
|---|---|---|
| Model | Qwen2.5-7B-Instruct, GGUF `Q4_K_M` (bartowski) | `Qwen/Qwen2.5-7B-Instruct-AWQ` |
| Quantization | 4-bit Q4_K_M, ~4.7 GB | AWQ 4-bit |
| Context | 16,384 tokens (`-c 16384`) | 16,384 (`--max-model-len 16384`) |
| Command | `llama-server -hf bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M -c 16384 -ngl 99 --jinja --port 8080 --host 127.0.0.1` | `vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --port 8000 --max-model-len 16384` |

**Why Qwen2.5-7B-Instruct:** it follows JSON schemas well for its size, it is multilingual, and it runs
comfortably on a laptop when quantized. Both servers expose the same OpenAI-compatible `/v1` API, so
`llm_backend.py` is one small client behind `generate(messages, temperature, max_tokens)`. You switch backends
in `.env` only. `generate_json` handles messy output:
- it extracts JSON from fenced code or surrounding prose,
- it fixes trailing commas,
- it retries once with a repair prompt,
- it strips `<think>` blocks from reasoning models.

I could not measure vLLM because I have no NVIDIA GPU. `eval/bench_backends.py` runs the comparison when one is available.

## 4. Prompts (`agents/prompts.py`)
1. **Fixed JSON schema in every step**, so output can be parsed and checked.
2. **`[S<n>]` tags in the input and slide-number lists in the output**, so grounding can be checked.
3. **Language rule:** JSON keys stay in English, values are in the requested language (Armenian and bilingual supported).
4. **Constraints taken from teaching practice:**
   - measurable objectives,
   - a hook at the start and a recap at the end,
   - an activity every 15–20 minutes,
   - no attempt to cover every slide.
5. **The model never writes URLs.** It selects search results by index.
6. **Critic prompt:** it receives the issues the code detected and returns the full fixed plan plus `review_notes`.
7. **Small targeted prompts for repairs** (concept check, exercise rewrite) with a worked format example.
   Small models follow a short, focused prompt far better than a long multi-rule one (see §6.3).

## 5. Tools
| Tool | Implementation | Reliability measures |
|---|---|---|
| Slide parsing / retrieval | pypdf (page = slide); python-pptx (text, tables, speaker notes); ~120-word chunks with 20-word overlap; self-written BM25 with Unicode tokens | Clear errors for wrong type, empty, encrypted, scanned or image-only files. Slide refs are validated, and missing refs are backfilled by retrieval |
| Web search | DuckDuckGo (`ddgs`) + **arXiv API** for original papers; Tavily if a key is set; Wikipedia fallback | URLs only come from the search engine; deduplicated; social media filtered; **off-topic filter** (a result must share ≥2 keywords with the slides); HEAD/GET link check |
| Email | `smtplib` STARTTLS 587 (Gmail App Password from `.env`); `.md` + `.html` attachments | Refuses to send without `confirmed=True`; email validation; dry-run mode |
| Logging / status | JSONL trace per chat, `/status`, `dashboard.py` (HTML trace viewer) | Step, status, seconds and error for every step; HTTP libraries silenced so the bot token never appears in logs |

## 6. Evaluation

### 6.1 Automated tests: `pytest -q`, 31 tests, offline, all passing
| Test | What it checks |
|---|---|
| `test_full_workflow` | Upload → plan → research → preview. All sections present; the plan adds up exactly to the requested duration; hallucinated slide numbers and search index dropped; an off-topic link (a TV show) filtered; a concept check inserted after a 30-minute lecture block; a vague exercise made concrete |
| `test_bad_files`, `test_image_only_pdf` | `.txt`, corrupted PDF, empty and scanned PDF each give a clear message and no crash |
| `test_failed_web_search_does_not_crash` | Search provider raises an error → package still built, "Web search was unavailable" shown, error listed in `/status` |
| `test_missing_email_blocks_plan`, `test_email_tool_guards` | Invalid email is rejected; sending without confirmation is refused |
| `test_send_requires_approval` | `/send` before approval fails; after approval an `.eml` with attachments is produced |
| `test_openai_compatible_roundtrip`, `..._unreachable` | Real HTTP client against a mock `/v1` server; clean `LLMError` when the server is down |
| `test_json_repair_retry`, `test_extract_json_variants` | Prose-only answer → repair retry succeeds; fenced JSON and trailing commas handled |
| `test_spelling_repair_against_slides`, `test_offtopic_filter`, `test_slide_range_format_and_concreteness`, `test_check_plan_rescales`, `test_parse_duration`, `test_parse_and_retrieve` | Helper logic |
| `tests/test_regressions.py` | Unsolvable or off-topic exercises are replaced; concept slides must mention the concept; parameter changes and outdated buttons cannot send an old package; busy sessions, failed regeneration and photo uploads are handled |

### 6.2 Real runs: DS 233 Lecture 9 *RAG* (66 slides, ~2,070 words), 75 min, English
I ran the full pipeline four times with the real model. Between runs I fixed the weaknesses each run exposed.
All four outputs are in `examples/` (`sample_output_run1..4.md`). In these development runs the audience was set to
3rd-year Data Science by mistake; the course audience is 4th-year Data Science and Computer Science students.

| | Run 1 (baseline) | Run 2 (+ search fixes) | **Run 3 (+ repairs)** | Run 4 (+ concrete exercises) |
|---|---|---|---|---|
| Wall-clock / LLM calls | 325 s / 9 | 231 s / 9 | **298 s / 11** | 336 s / 11 |
| On-topic links / total | **0 / 5** | 5 / 5 | **4 / 4** | 4 / 4 |
| Items grounded in slides | 10/11 | 8/9 | **7/9** (+1 correctly flagged weak) | 6/9 (+2 weak) |
| Plan = exactly 75 min | table yes, log says 68 | yes (auto-fixed) | yes (auto-fixed) | yes (auto-fixed) |
| Max consecutive lecture | 9 min | 48 min | **17 min** (concept check inserted) | 14 min |
| Exercise gradable | vague | vague | inputs missing | concrete, but off-topic |

What each run exposed and how I fixed it:
- **Run 1:** the model misspelled RETRO as "RETRON". The search then returned DNA "retron" papers, a *Silicon Valley* TV episode
  and an unrelated robotics "REALM" paper. → I added spelling repair against the slide vocabulary, field words in every
  query, an off-topic filter, and an arXiv API search. From run 2 on, **every link is on topic**
  (papers hosted on arXiv, Wikipedia on RAG, and tutorials).
- **Run 2:** empty slide references, 48 minutes of lecture in a row, and a vague exercise. The LLM critic was told
  about the lecture-length problem and ignored it. → I added slide backfill by retrieval and the targeted repair step.
  With a 7B model, a small dedicated prompt fixed what the general critic prompt did not.
- **Run 4:** the exercise rewrite produced concrete inputs, but from **chemistry**, and its expected answer is
  questionable. The grounding check flagged it ⚠️ weak (support 0.11), so the system detected the problem itself.
  → The prompt now requires the lecture's own terms. Code also rejects exercises with missing or off-topic inputs and
  falls back to a concept-matching exercise built from the concept map. These later changes are covered by automated
  tests; the runs above predate them.

**Run 5 (final-audience sample, 2026-12-13):** The pipeline completed in 404.1 s with 12 LLM calls (382.6 s in the
LLM, 5,073 completion tokens), using `qwen2.5-7b-instruct-q4_k_m`. The run log records `Darwin arm64`; it does not
record the Mac model or RAM. The generated package uses the corrected 4th-year CSE audience. Manual review caught an
incorrect TF-IDF answer key: the model assigned nonzero IDF to a term present in all documents and ranked terms rather
than documents. The example output was corrected and checked by hand. This run shows why generated teaching content
still needs human review; the run log records the original generation before the manual correction.

### 6.3 Grounding check
Each plan item and exercise is labeled:
- **📑 slides:** at least 12% of its content words appear on the slides it cites,
- **⚠️ weak:** it cites slides, but they barely support it,
- **🧠 general:** it cites no slides.

Links are labeled W1…Wn. In run 3, 7 of 9 items were grounded. "Example: Inverse Cloze Task" was **correctly flagged weak**:
it cites S36–S41, but the Inverse Cloze Task is on S23.

**Manual spot check (run 3) against the slide text: 4 of 5 claims correct.**
- ✅ "400M BART with a 21M-chunk Wikipedia data store, matching 11B models" (S40)
- ✅ "initialized with DPR BERT and pretrained BART" (S38)
- ✅ "a single retrieved document as the latent factor" (S36)
- ✅ "RETRO: chunk-level retrieval via cross-attention" (S48)
- ✅ "RePLUG: dual-encoder dense retriever, retriever fine-tuned to raise answer probability" (S53, S55)
- ❌ the summary says off-the-shelf retrievers have "lower serving costs", but S60 says **"Expensive to serve"**.

The lexical check cannot catch this contradiction, because the words overlap. This is the main limitation of the grounding method (§7).

### 6.4 Failure tests
| Case | Bot behavior |
|---|---|
| Upload a `.docx` or an image file | "⚠️ '…' is not supported. Please send a PDF (or PPTX)." |
| Send a photo or other media | "⚠️ Photos and other media are not supported…" |
| Scanned or image-only PDF | "Almost no text could be extracted (scanned/image-only slides?)…" |
| Invalid email in the dialog | "⚠️ '…' doesn't look like a valid email. Try again.", then asks again |
| `/send` before approval | "I need your confirmation first", then shows the preview again |
| Web search fails (no network / provider error) | Package still produced; "Web search was unavailable" in the package; reason in `/status` |
| LLM server not running | "❌ The local LLM is not reachable…" plus how to start it |

### 6.5 Latency: llama.cpp, Qwen2.5-7B Q4_K_M (Metal)

The logs for runs 1–4 record `Darwin arm64` but do not identify the Mac model or RAM, so those hardware details are
not attributed to these measurements. Run 5 is the later final-audience generation; its log also records `Darwin arm64`.

| Run | Wall-clock | LLM calls | LLM time | Generated tokens | Effective tok/s* |
|---|---|---|---|---|---|
| 1 | 325 s | 9 | 298 s | 5,354 | 17.9 |
| 2 | 231 s | 9 | 210 s | 4,080 | 19.4 |
| 3 | 298 s | 11 | 284 s | 5,423 | 19.1 |
| 4 | 336 s | 11 | 320 s | 5,869 | 18.4 |
| 5 (final-audience sample) | 404 s | 12 | 383 s | 5,073 | 13.3 |

*Generated tokens divided by total LLM time; this includes prompt processing of up to ~9k-character slide batches.
Per step across runs 1–4: summarize 65–125 s, concept map 32–59 s, plan draft 40–56 s, critic revision 49–71 s,
web search + link checks 14–26 s, each repair call 5–9 s, ingest under 0.3 s. Across the five logged runs, package
generation took about 3.9–6.7 minutes. Over 90% of the time is spent in the LLM, so a GPU running vLLM, or a smaller
3B model (`MODEL=3b`), would be the main speed-up.

## 7. Limitations and future work
- **Lexical grounding is a proxy.** It cannot catch contradictions such as "lower" vs "expensive" serving cost (§6.3).
  An NLI model or an LLM-as-judge pass per claim would catch them.
- **7B model quality.** It ignores some rules in long prompts, for example breaking up lecture time.
  I compensate with code checks and targeted repair prompts, but exercise answers can still be wrong.
  A 14B model (`MODEL=14b`, fits in 16 GB) is the easy upgrade.
- **The fallback exercise is simple.** It tests recall of concepts, and its quality depends on the concept map.
- **No OCR or vision.** Formulas and diagrams drawn as images (e.g. the contrastive loss on S22) are invisible.
  OCR or a vision-language model would fix this.
- **BM25 misses synonyms.** A multilingual embedding retriever (e.g. bge-m3) would help, especially for Armenian.
- **Armenian/bilingual output** is implemented through the language rule but was not evaluated here.
- **Sessions live in memory** and are lost on restart; SQLite would fix this. Free search providers sometimes
  rate-limit (HTTP 429). This is handled by provider fallback.

**Use of AI tools and sources.** The code, prompts and this report were developed with the help of an AI assistant
(Claude), as permitted for this assignment. I ran, tested and reviewed everything, and all five real runs above were
executed on my machine. Libraries: python-telegram-bot, openai-python, pypdf, python-pptx, ddgs, httpx, llama.cpp,
Qwen2.5. Inspiration: ArmLLM agents materials (github.com/osoblanco/ArmLLM).
