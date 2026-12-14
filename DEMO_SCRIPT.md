# Demo video script (about 2–3 minutes)

Record with **Cmd+Shift+5 → Record Selected Portion**. Keep Telegram and one or two Terminal windows visible. Do one practice run first; do not show your `.env`, bot token, App Password, private inbox details, or other chats.

## Main demonstration

1. Show the model server running in Terminal 1. In Terminal 2, from the project folder, run `curl -s http://localhost:8080/v1/models`, then `bash scripts/start_bot.sh`. Say: “The language model runs locally through llama.cpp.”
2. In Telegram, show `/start` and `/help`.
3. Send one unsupported `.docx` file and one photo; show that each is rejected.
4. Send `examples/real_slides/RAG.pdf`. Show the parsed slide count.
5. Send `/plan`. Answer duration `75`, audience `4th-year Data Science and Computer Science undergraduates, AUA College of Science and Engineering`, language `English`, then an invalid email followed by your own email address.
6. Show a couple of progress messages, then the preview and attached `teaching_package.md`. Point to the 75-minute plan, exercise answer, and slide references.
7. Send `/research` and show the resources. Send `/send` before approval and show that it asks for confirmation. Press **Approve & send**. If email is configured with `EMAIL_DRY_RUN=0`, show the resulting email and attachments without revealing private details. If using `EMAIL_DRY_RUN=1`, show the `.eml` output in `logs/outbox` instead; it is not delivered to an inbox.
8. Show `/status`. Optionally open `logs/dashboard.html` after running `python dashboard.py`.

## Optional failure case (add 20–30 seconds)

Stop the bot with Ctrl+C. Restart from the project folder with `SEARCH_PROVIDERS=none python bot.py`. Upload `examples/sample_slides.pdf`, then send `/research`. Show the “Web search failed or returned nothing usable” message. This verifies the search-failure path without rerunning the full plan.

## Finish

Stop screen recording. Join multiple clips in QuickTime with **Edit → Add Clip to End**. Watch the exported video once to check that the text is readable and no secret is visible. Save the final video in the submission folder.
