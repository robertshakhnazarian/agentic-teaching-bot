"""Telegram front-end (python-telegram-bot v21+).

Run:  python bot.py      (settings in .env, see .env.example)
"""
from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.ext import (Application, CallbackQueryHandler, CommandHandler, ContextTypes,
                          MessageHandler, filters)

import llm_backend
from agents import orchestrator as orch
from agents.orchestrator import Session, Stage
from tools.email import EmailError, is_valid_email
from tools.logger import log
from tools.slides import SUPPORTED, SlideParseError, MAX_FILE_MB

load_dotenv()
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
SESSIONS: dict[int, Session] = {}
AWAITING: dict[int, str] = {}       # chat_id -> parameter we are waiting for
PENDING_PLAN: set[int] = set()       # chats that asked for /plan and are filling parameters

LANG_ALIASES = {"en": "English", "eng": "English", "english": "English",
                "hy": "Armenian", "arm": "Armenian", "armenian": "Armenian", "հայերեն": "Armenian",
                "ru": "Russian", "russian": "Russian",
                "bilingual": "Bilingual Armenian/English", "hy+en": "Bilingual Armenian/English",
                "en+hy": "Bilingual Armenian/English"}

QUESTIONS = {
    "duration": "⏱ How long is the lecture? (e.g. `75`, `90 min`, `1h30`)",
    "audience": "👥 Who is the target audience? (e.g. `4th-year CS and Data Science undergraduates, know Python and basic ML`)",
    "language": "🌐 Output language? (`English`, `Armenian`, `bilingual`, or any other language)",
    "email": "📧 Recipient email for the final package?",
}

HELP = f"""*Commands*
/start – introduction and example
/help – this message
/plan – run the lesson-planning workflow on the uploaded slides
   one-shot form: `/plan 90 | 4th-year CS students | English | me@aua.am`
/research – compact list of supporting web resources
/status – uploaded file, current state, parameters, last agent steps, errors
/send – email the latest *approved* package
/email `addr` · /language `name` · /duration `min` · /audience `text` – change one parameter
/reset – forget the current file and outputs

*How to use*: 1) send slides as a file (PDF; PPTX also works), 2) /plan, 3) answer the questions,
4) check the preview, 5) press ✅ Approve & send.

*Limitations*: max {MAX_FILE_MB} MB; scanned (image-only) slides cannot be read; a local LLM needs
about 4–6 min per package; web links depend on the search provider being reachable."""


# ------------------------------------------------------------------ helpers
def session(chat_id: int) -> Session:
    if chat_id not in SESSIONS:
        SESSIONS[chat_id] = Session(chat_id=chat_id)
    return SESSIONS[chat_id]


def parse_duration(text: str) -> int | None:
    t = text.lower().replace(" ", "")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)h(?:(\d+)(?:m|min)?)?", t)
    if m:
        mins = round(float(m.group(1)) * 60) + int(m.group(2) or 0)
    else:
        m = re.search(r"\d+", t)
        mins = int(m.group()) if m else None
    return mins if mins and 10 <= mins <= 300 else None


def parse_language(text: str) -> str:
    t = text.strip()
    return LANG_ALIASES.get(t.lower(), t.title()[:40])


async def reply_long(update: Update, text: str, **kw):
    for i in range(0, len(text), 3900):
        await update.effective_chat.send_message(text[i:i + 3900], **kw)


BUSY = "⏳ I'm still working on your last request. Please wait, or check /status."


def preview_keyboard(preview_id: str) -> InlineKeyboardMarkup:
    def button(label: str, action: str):
        return InlineKeyboardButton(label, callback_data=f"{action}:{preview_id}")

    return InlineKeyboardMarkup([
        [button("✅ Approve & send", "approve")],
        [button("📧 Change email", "chg_email"), button("🔁 Regenerate", "regen")],
        [button("❌ Cancel", "cancel")]])


def preview_text(s: Session) -> str:
    p, plan = s.params, s.plan
    lines = [f"📋 PREVIEW — {plan.get('title')}", f"{p.duration} min · {p.audience} · {p.language}", "",
             "🎯 Objectives:"]
    lines += [f" {i}. {o}" for i, o in enumerate(plan.get("learning_objectives", []), 1)]
    lines += ["", "🗓 Timed plan:"]
    for it in plan.get("plan", []):
        refs = f" [{', '.join('S%d' % n for n in it.get('slides', []))}]" if it.get("slides") else ""
        lines.append(f" {orch._clock(it['start'])}–{orch._clock(it['end'])}  {it.get('activity')}{refs}")
    lines += ["", "✍️ Exercises:"]
    lines += [f" • {e.get('title')} ({e.get('minutes')} min)" for e in plan.get("exercises", [])]
    lines += ["", "🔗 Resources:"]
    lines += [f" [{r['id']}] {r['title']}\n     {r['url']}" for r in s.resources] or [" (web search unavailable)"]
    if s.grounding:
        c = s.grounding["counts"]
        lines += ["", f"🧭 Grounding: {c['slides']} grounded in slides, {c['weak']} weak, {c['general']} general"]
    lines += ["", "─" * 20, f"📧 EMAIL PREVIEW\nTo: {p.email}\nSubject: {s.email_subject}\n", s.email_body or "",
              "", "(The full package is attached to this message and will be included in the email.)"]
    return "\n".join(lines)


def make_progress(context: ContextTypes.DEFAULT_TYPE, chat_id: int, loop: asyncio.AbstractEventLoop):
    """Thread-safe progress callback: orchestrator runs in a worker thread."""
    def _cb(msg: str):
        asyncio.run_coroutine_threadsafe(context.bot.send_message(chat_id, msg), loop)
    return _cb


# ----------------------------------------------------------------- commands
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "👋 Hi! I'm the *AUA NLP Teaching Assistant*.\n\n"
        "Send me lecture slides (PDF or PPTX) and I will:\n"
        "• read them and build a concept map,\n• draft a timed lesson plan with objectives & exercises,\n"
        "• find supporting web resources,\n• show you a preview, and email it after you approve.\n\n"
        "*Example*: upload `lecture5_attention.pdf`, then send\n"
        "`/plan 90 | 4th-year CS and DS undergrads | English | prof@aua.am`\n\n"
        "Everything runs on a local LLM. Type /help for all commands.", parse_mode="Markdown")


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(HELP, parse_mode="Markdown")


async def status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    s = session(update.effective_chat.id)
    p = s.params
    be = llm_backend.get_backend()
    healthy = await asyncio.to_thread(be.health) if hasattr(be, "health") else True
    stats = ""
    if getattr(be, "calls", 0):
        stats = f", {be.calls} calls, avg {be.total_seconds / be.calls:.1f}s/call"
    text = (f"📁 File: {s.file_name or '—'}" + (f" ({len(s.slides)} slides)" if s.slides else "") + "\n"
            f"🔄 State: {s.stage.value}" + (" ✅ approved" if s.approved else "") + "\n"
            f"⚙️ Parameters: duration={p.duration or '—'}, audience={p.audience or '—'}, "
            f"language={p.language}, email={p.email or '—'}\n"
            f"🤖 LLM: {getattr(be, 'name', '?')} / {getattr(be, 'model', '?')} — "
            f"{'online' if healthy else 'OFFLINE'}{stats}\n"
            f"🔗 Resources: {len(s.resources)}\n\n"
            f"🪵 Last agent steps:\n{s.tracer.summary()}\n")
    if s.errors:
        text += "\n❗ Errors:\n" + "\n".join(f"• {e}" for e in s.errors[-5:])
    await reply_long(update, text)


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat = update.effective_chat.id
    if session(chat).busy:
        await update.message.reply_text(BUSY)
        return
    SESSIONS.pop(chat, None)
    AWAITING.pop(chat, None)
    PENDING_PLAN.discard(chat)
    await update.message.reply_text("🧹 Session cleared. Send new slides whenever you're ready.")


async def set_param_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    name = update.message.text.split()[0].lstrip("/").split("@")[0]
    name = {"lang": "language"}.get(name, name)
    value = " ".join(context.args)
    if not value:
        AWAITING[update.effective_chat.id] = name
        await update.message.reply_text(QUESTIONS[name], parse_mode="Markdown")
        return
    await apply_param(update, context, name, value)


async def apply_param(update: Update, context: ContextTypes.DEFAULT_TYPE, name: str, value: str) -> bool:
    s = session(update.effective_chat.id)
    if s.busy:
        await update.message.reply_text(BUSY)
        return False
    value = value.strip()
    before = getattr(s.params, name)
    if name == "duration":
        d = parse_duration(value)
        if not d:
            await update.message.reply_text("⚠️ Please give a duration between 10 and 300 minutes, e.g. `90`.",
                                            parse_mode="Markdown")
            return False
        s.params.duration = d
    elif name == "audience":
        if len(value) < 3:
            await update.message.reply_text("⚠️ Please describe the audience in a few words.")
            return False
        s.params.audience = value[:200]
    elif name == "language":
        s.params.language = parse_language(value)
    elif name == "email":
        if not is_valid_email(value):
            await update.message.reply_text(f"⚠️ '{value}' doesn't look like a valid email. Try again.")
            return False
        s.params.email = value
        if s.markdown and value != before:  # changing recipient requires a fresh confirmation
            s.approved = False
            s.stage = Stage.PREVIEW
            s.new_preview_id()
    AWAITING.pop(update.effective_chat.id, None)
    stale = False
    if name != "email" and getattr(s.params, name) != before:
        stale = s.markdown is not None
        if name == "language":
            s.reset_outputs()  # summary and concept map are written in the old language
        else:
            s.clear_plan()
    if stale:
        await update.message.reply_text(f"✔️ {name} = {getattr(s.params, name)}. The old preview is no longer "
                                        "valid. Run /plan to regenerate.")
    else:
        await update.message.reply_text(f"✔️ {name} = {getattr(s.params, name)}")
    return True


async def ask_next_or_run(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat = update.effective_chat.id
    s = session(chat)
    missing = s.params.missing()
    if missing:
        AWAITING[chat] = missing[0]
        await update.effective_chat.send_message(QUESTIONS[missing[0]], parse_mode="Markdown")
        return
    PENDING_PLAN.discard(chat)
    await run_plan(update, context)


async def plan(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat = update.effective_chat.id
    s = session(chat)
    if not s.slides:
        await update.message.reply_text("📎 Please upload your lecture slides (PDF or PPTX) first.")
        return
    if s.busy:
        await update.message.reply_text(BUSY)
        return
    raw = " ".join(context.args)
    if raw:
        parts = [x.strip() for x in raw.split("|")]
        for name, val in zip(["duration", "audience", "language", "email"], parts):
            if val:
                if not await apply_param(update, context, name, val):
                    return
    PENDING_PLAN.add(chat)
    await ask_next_or_run(update, context)


async def run_plan(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat = update.effective_chat.id
    s = session(chat)
    p = s.params
    if s.busy:
        await context.bot.send_message(chat, BUSY)
        return
    s.busy = True
    try:
        await context.bot.send_message(chat, f"🚀 Planning a {p.duration}-min session for '{p.audience}' in "
                                             f"{p.language}. This takes about 4–6 minutes on a local model…")
        await context.bot.send_chat_action(chat, ChatAction.TYPING)
        progress = make_progress(context, chat, asyncio.get_running_loop())
        md = await asyncio.to_thread(orch.run_plan, s, progress)
    except llm_backend.LLMError as e:
        await context.bot.send_message(chat, f"❌ The local LLM is not reachable or failed.\n{e}\n"
                                             "Check that vLLM / llama-server is running (see README), then /plan again.")
        return
    except Exception as e:
        await context.bot.send_message(chat, f"❌ Planning failed: {e.__class__.__name__}: {str(e)[:300]}\n"
                                             "See /status for details; try /plan again.")
        return
    finally:
        s.busy = False
    await send_preview(chat, context, s, md)


async def send_preview(chat: int, context: ContextTypes.DEFAULT_TYPE, s: Session, md: str | None = None):
    md = md or s.markdown
    text = preview_text(s)
    for i in range(0, len(text), 3900):
        await context.bot.send_message(chat, text[i:i + 3900])
    await context.bot.send_document(chat, document=md.encode("utf-8"), filename="teaching_package.md",
                                    caption=f"Full package · ⏱ {s.tracer.total_seconds()}s",
                                    reply_markup=preview_keyboard(s.preview_id))


async def research_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat = update.effective_chat.id
    s = session(chat)
    if not s.slides:
        await update.message.reply_text("📎 Upload slides first, then /research.")
        return
    if s.busy:
        await update.message.reply_text(BUSY)
        return
    if s.resources:
        res = s.resources
    else:
        s.busy = True
        try:
            await update.message.reply_text("🌐 Analysing slides and searching the web…")
            res = await asyncio.to_thread(orch.run_research_only, s,
                                          make_progress(context, chat, asyncio.get_running_loop()))
        except llm_backend.LLMError as e:
            await update.message.reply_text(f"❌ Local LLM unavailable: {e}")
            return
        finally:
            s.busy = False
    if not res:
        await update.message.reply_text("⚠️ Web search failed or returned nothing usable. "
                                        f"{s.errors[-1] if s.errors else ''}\nTry again later with /research.")
        return
    lines = ["🔗 Supporting resources:"]
    for r in res:
        lines.append(f"\n[{r['id']}] {r['title']}\n{r['url']}\n→ {r['why']}")
    await reply_long(update, "\n".join(lines), disable_web_page_preview=True)


async def send_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    s = session(update.effective_chat.id)
    if s.busy:
        await update.message.reply_text(BUSY)
        return
    if not s.markdown:
        await update.message.reply_text("Nothing to send yet — upload slides and run /plan.")
        return
    if not s.approved:
        await update.message.reply_text("I need your confirmation first. Please review the preview:")
        await send_preview(update.effective_chat.id, context, s)
        return
    await do_send(update.effective_chat.id, context, s)


async def do_send(chat: int, context: ContextTypes.DEFAULT_TYPE, s: Session):
    s.busy = True
    try:
        status_msg = await asyncio.to_thread(orch.send, s)
        await context.bot.send_message(chat, f"📨 {status_msg}")
    except (EmailError, RuntimeError) as e:
        s.errors.append(str(e))
        await context.bot.send_message(chat, f"❌ {e}")
    finally:
        s.busy = False


async def on_button(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    chat = q.message.chat_id
    s = session(chat)
    action, _, preview_id = q.data.partition(":")
    if s.busy:
        await context.bot.send_message(chat, BUSY)
        return
    if preview_id != s.preview_id:
        await q.edit_message_reply_markup(None)
        await context.bot.send_message(chat, "⚠️ That preview is outdated. Use /send to see the current one, "
                                             "or /plan to create a new one.")
        return
    if action == "approve":
        try:
            orch.approve(s)
        except RuntimeError as e:
            await context.bot.send_message(chat, f"⚠️ {e}")
            return
        s.busy = True  # blocks a double tap while Telegram calls are in flight
        try:
            await q.edit_message_reply_markup(None)
            await context.bot.send_message(chat, f"✅ Approved. Sending to {s.params.email}…")
            await do_send(chat, context, s)
        finally:
            s.busy = False
    elif action == "chg_email":
        s.approved = False
        AWAITING[chat] = "email"
        await context.bot.send_message(chat, QUESTIONS["email"])
    elif action == "regen":
        await q.edit_message_reply_markup(None)
        await run_plan(update, context)
    elif action == "cancel":
        s.approved, s.stage = False, Stage.PREVIEW
        s.new_preview_id()  # older copies of the buttons stop working
        await q.edit_message_reply_markup(None)
        await context.bot.send_message(chat, "Cancelled — nothing was sent. You can change parameters and /plan again.")


async def on_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat = update.effective_chat.id
    s = session(chat)
    doc = update.message.document
    name = doc.file_name or "upload"
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED:
        await update.message.reply_text(f"⚠️ '{name}' is not supported. Please send a PDF (or PPTX).")
        return
    if doc.file_size and doc.file_size > MAX_FILE_MB * 1024 * 1024:
        await update.message.reply_text(f"⚠️ File is larger than {MAX_FILE_MB} MB.")
        return
    if s.busy:
        await update.message.reply_text(BUSY)
        return
    s.busy = True
    try:
        folder = DATA_DIR / str(chat)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"slides{ext}"
        tg_file = await doc.get_file()
        await tg_file.download_to_drive(path)
        try:
            info = await asyncio.to_thread(orch.ingest, s, path, name)
        except SlideParseError as e:
            s.errors.append(str(e))
            await update.message.reply_text(f"❌ I couldn't use this file: {e}")
            return
    finally:
        s.busy = False
    await update.message.reply_text(f"✅ {info}")
    if chat in PENDING_PLAN or update.message.caption and update.message.caption.startswith("/plan"):
        PENDING_PLAN.add(chat)
        await ask_next_or_run(update, context)
    else:
        await update.message.reply_text("Next: /plan (I'll ask for duration, audience, language and email), "
                                        "or /research for links only.")


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat = update.effective_chat.id
    name = AWAITING.get(chat)
    if not name:
        await update.message.reply_text("Send me slides (PDF/PPTX) or use /help.")
        return
    ok = await apply_param(update, context, name, update.message.text)
    if not ok:
        return
    s = session(chat)
    if chat in PENDING_PLAN:
        await ask_next_or_run(update, context)
    elif name == "email" and s.markdown:
        await context.bot.send_message(chat, "Recipient updated — please confirm again:")
        await send_preview(chat, context, s)


async def on_media(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("⚠️ Photos and other media are not supported. "
                                    "Please send a PDF (or PPTX) as a file.")


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE):
    log.exception("Unhandled error", exc_info=context.error)
    if isinstance(update, Update) and update.effective_chat:
        await update.effective_chat.send_message("❌ Something went wrong. Details are in /status; please try again.")


def main():
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is not set (copy .env.example to .env).")
    app = Application.builder().token(token).concurrent_updates(True).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("plan", plan))
    app.add_handler(CommandHandler("research", research_cmd))
    app.add_handler(CommandHandler("status", status))
    app.add_handler(CommandHandler("send", send_cmd))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(CommandHandler(["email", "language", "lang", "duration", "audience"], set_param_cmd))
    app.add_handler(CallbackQueryHandler(on_button))
    app.add_handler(MessageHandler(filters.Document.ALL, on_document))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_handler(MessageHandler(filters.ATTACHMENT & ~filters.Document.ALL, on_media))
    app.add_error_handler(on_error)
    log.info("Bot started. LLM backend: %s", os.getenv("LLM_BASE_URL"))
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
