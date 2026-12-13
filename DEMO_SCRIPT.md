# Demo video script (about 3–4 minutes)

Record with **Cmd+Shift+5 → Record Selected Portion** (screen + mic). Put Telegram on the left and the
terminal (or `logs/dashboard.html`) on the right.

| # | What to show | What to say |
|---|---|---|
| 1 | Terminal: `llama-server` running, then `curl localhost:8080/v1/models` | "The model is Qwen2.5-7B-Instruct Q4_K_M, running locally with llama.cpp on my Mac (Metal). No cloud API." |
| 2 | Telegram: `/start`, then `/help` | "These are the bot's commands." |
| 3 | Send a `.docx` file, then a photo | "Bad files are rejected with a clear message." (failure test) |
| 4 | Send the real lecture PDF | "It parsed N slides into retrieval chunks." |
| 5 | `/plan`, answer duration `75`, audience, `English`, then type `wrong-email` before the real address | "Invalid emails are refused." (failure test) |
| 6 | Progress messages appear | "Summary → concept map → plan grounded in retrieved slides → web search → review/revision." |
| 7 | Preview + `teaching_package.md` | Point at the timed plan adding up to 75 min, the [S#] slide references, the links, the grounding table |
| 7b | `/research` | "These are the supporting web resources." |
| 8 | `/send` **before** pressing approve | "Nothing is sent without confirmation. The bot shows the preview again." |
| 9 | Press **✅ Approve & send**, then show the email in your inbox with attachments | "The email arrives with .md and .html attachments." |
| 10 | `/status` and `python dashboard.py` → open `logs/dashboard.html` | "Every agent step is logged with its timing." |
| 11 | Stop the bot, run `SEARCH_PROVIDERS=none python bot.py`, send the slides, then `/plan` | "If web search fails, the package is still built and says so." (failure test) |
