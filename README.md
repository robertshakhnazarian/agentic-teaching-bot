# Agentic Telegram Teaching Assistant

**AUA NLP homework.** A Telegram bot that takes lecture slides (PDF/PPTX) and runs a **local LLM**
(vLLM or llama.cpp). From the slides it builds a teaching package with objectives, a timed plan, exercises,
checked web resources and grounding labels. It shows you a **preview** and emails the package
**only after you approve it**.

```
Telegram ─► bot.py ─► Session state (FSM) ─► agents/orchestrator.py
                                              ├─ tools/slides.py      parse PDF/PPTX → chunks → BM25 retrieval [S#]
                                              ├─ tools/web_search.py  DuckDuckGo + arXiv (+Tavily/Wikipedia), off-topic filter, link check
                                              ├─ tools/email.py       SMTP (STARTTLS/SSL), sends only after confirmation
                                              └─ tools/logger.py      JSONL traces, /status, dashboard.py
                         llm_backend.py ─► vLLM or llama.cpp (OpenAI-compatible /v1 API)
```

Workflow (each step is traced and has a fallback):
`ingest → summarize (map-reduce) → concept map → plan draft (RAG per concept) → web research →
revise (code checks + LLM critic) → targeted repairs (concept checks, concrete exercises) → grounding check →
render + email draft → PREVIEW → approve → send`

## 0. Quick start on macOS (Apple Silicon)

```bash
bash scripts/setup_mac.sh        # brew llama.cpp + venv + deps + .env + tests
# fill .env: TELEGRAM_BOT_TOKEN, SMTP_* (or EMAIL_DRY_RUN=1)
bash scripts/start_llm.sh        # terminal 1: Qwen2.5-7B Q4_K_M on Metal (MODEL=14b for the 14B model)
bash scripts/start_bot.sh        # terminal 2: waits for the LLM, then starts the bot
bash scripts/make_sample.sh path/to/lecture.pdf   # sample package + latency log
```
See `DEMO_SCRIPT.md` for what to record in the demo video.

## 1. Setup (manual / Linux)

```bash
git clone <your-repo-url> agentic-teaching-bot && cd agentic-teaching-bot
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                       # then fill in the values
```

1. **Telegram token:** message [@BotFather](https://t.me/BotFather), send `/newbot`, and put the token in `TELEGRAM_BOT_TOKEN`.
2. **Email:** for Gmail, turn on 2-step verification, create an **App Password** and set `SMTP_*`.
   For a safe demo, set `EMAIL_DRY_RUN=1`. Emails are then saved to `logs/outbox/*.eml` and not sent.
3. **LLM server:** use one of the options below.

### 2a. vLLM (GPU)

```bash
pip install vllm
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.90
# .env: LLM_BACKEND=vllm  LLM_BASE_URL=http://localhost:8000/v1  LLM_MODEL=Qwen/Qwen2.5-7B-Instruct-AWQ
```
AWQ 4-bit needs about 6 GB of VRAM. With a 16 GB+ GPU you can use `Qwen/Qwen2.5-7B-Instruct` (bf16) instead.

### 2b. llama.cpp (CPU / Apple Silicon / small GPU)

```bash
# macOS: brew install llama.cpp      Linux/Windows: release binaries from github.com/ggml-org/llama.cpp
llama-server -hf bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M -c 16384 --port 8080 -ngl 99 --jinja
# .env: LLM_BACKEND=llamacpp  LLM_BASE_URL=http://localhost:8080/v1  LLM_MODEL=qwen2.5-7b-instruct-q4_k_m
```
On a machine without a GPU, use `-ngl 0`. With low RAM, use `Qwen2.5-3B-Instruct-GGUF:Q4_K_M`.

Check that the server answers: `curl $LLM_BASE_URL/models`.
To switch backends, change the three `LLM_*` lines. The code stays the same, because both servers expose the OpenAI API.
Any wrapper must provide `generate(messages, temperature, max_tokens)` (see `llm_backend.py`).

### 3. Run

```bash
python bot.py                         # the Telegram bot
pytest -q                             # 31 offline tests (fake LLM + mocked search), no GPU/network needed
python run_pipeline.py examples/real_slides/RAG.pdf --duration 75 \
       --audience "4th-year Data Science and Computer Science undergraduates, AUA College of Science and Engineering" --language English --email you@x.com \
       --out examples/sample_output.md          # same workflow without Telegram + latency stats
python dashboard.py                   # logs/dashboard.html: agent trace viewer (bonus)
python eval/bench_backends.py examples/sample_slides.pdf \
       --backend vllm=http://localhost:8000/v1=Qwen/Qwen2.5-7B-Instruct-AWQ \
       --backend llamacpp=http://localhost:8080/v1=qwen2.5-7b-instruct-q4_k_m   # vLLM vs llama.cpp (bonus)
```

## 4. Using the bot

| Command | Behavior |
|---|---|
| `/start` | Introduction and an example |
| `/help` | Commands, arguments and limitations |
| *(send a file)* | Parses the PDF/PPTX and reports slides, words and chunks. Bad files get a clear error |
| `/plan` | Asks for any missing duration, audience, language or email, then runs the workflow and shows the **preview** + `teaching_package.md` with ✅ Approve & send / 📧 Change email / 🔁 Regenerate / ❌ Cancel |
| `/plan 90 \| 4th-year CS \| English \| me@aua.am` | One-shot form |
| `/research` | Short list of verified web resources with justifications |
| `/status` | File, state, parameters, LLM health and stats, last agent steps, errors |
| `/send` | Sends the **approved** package. If it is not approved yet, shows the preview again and asks for confirmation |
| `/email` `/language` `/duration` `/audience` | Change one parameter. Changing the email removes the approval |
| `/reset` | Clears the session |

Languages: `English`, `Armenian` (`hy`), `bilingual` (Armenian + English), or any other language name.

## 5. Reliability features

* **No secrets in code.** Everything comes from `.env`, and `.env` is git-ignored. httpx request logging is silenced so the bot token does not show up in logs.
* **Email needs explicit approval.** The approval is a button press. `tools/email.send_email` also refuses to send without `confirmed=True`.
* **No fake links.** The LLM never writes URLs. It proposes queries and then picks search results *by index*. Every link is HTTP-checked, and results that share fewer than 2 keywords with the slides are dropped as off-topic.
* **Grounding.** Every plan item carries slide citations. Citations to slides that don't exist are removed. Lexical support is measured and each item is labeled 📑 slides / ⚠️ weak / 🧠 general.
* **Realistic timing.** Code checks that the timed plan adds up to exactly the requested duration (and repairs it if not). It also checks for an exercise with an expected answer, a final recap, and no more than 25 minutes of lecturing in a row. An LLM critic then revises the plan, and the revision is kept only if it has no more issues than the draft.
* **Failures don't crash the bot.** Bad, empty, scanned or encrypted files get clear messages. A failed web search means the package is built without links and the reason is shown in `/status`. If the LLM is down, the bot says so. Invalid JSON from the model gets one automatic repair retry.

## 6. Repository

```
bot.py                 Telegram UI, parameter dialog, preview/approve/send
llm_backend.py         generate()/generate_json() over vLLM or llama.cpp
agents/orchestrator.py state machine + 8 workflow steps
agents/prompts.py      all prompts (JSON schemas, language rules)
tools/slides.py        PDF/PPTX parsing, chunking, BM25 retrieval
tools/web_search.py    search providers, dedup, link verification
tools/email.py         SMTP sending, validation, dry-run
tools/logger.py        traces (logs/trace_<chat>.jsonl), status summary
dashboard.py           HTML trace viewer
run_pipeline.py        CLI runner (sample output + latency)
eval/bench_backends.py vLLM vs llama.cpp comparison
tests/                 offline evaluation tests
examples/              sample slides (+ generator) and sample output
REPORT.md              design report
```

## 7. Project documents

- [Design report (PDF)](Report.pdf) and [editable report](REPORT.md).
- [Reviewed RAG sample package](examples/sample_output.md) with [HTML version](examples/sample_output.html).
- [Demo recording guide](DEMO_SCRIPT.md).

## 8. Credits
Inspired by the ArmLLM agents materials (github.com/osoblanco/ArmLLM/tree/main/2025/Agents).
Libraries: python-telegram-bot, openai-python, pypdf, python-pptx, ddgs, httpx, vLLM, llama.cpp.
Parts of the code were written with help from an AI assistant (Claude). I reviewed and tested all of it (see REPORT.md §7).
