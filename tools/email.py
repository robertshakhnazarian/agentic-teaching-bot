"""Tool 3: email sending (SMTP).

* Credentials only from environment variables (never in code / repo).
* Works with Gmail (App Password), Outlook, Mailtrap (for safe demos), etc.
* STARTTLS on 587 or implicit SSL on 465.
* EMAIL_DRY_RUN=1 writes the .eml to logs/outbox/ instead of sending
  (handy for demos/tests without a real mailbox).
* The bot only calls `send_email` after explicit user confirmation; this module
  additionally refuses to send unless `confirmed=True` is passed.
"""
from __future__ import annotations

import os
import re
import smtplib
import ssl
import time
from email.message import EmailMessage
from pathlib import Path

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


class EmailError(RuntimeError):
    pass


def is_valid_email(addr: str | None) -> bool:
    return bool(addr) and bool(EMAIL_RE.match(addr.strip()))


def build_message(to: str, subject: str, body: str,
                  attachments: list[tuple[str, bytes, str]] | None = None) -> EmailMessage:
    sender = os.getenv("SMTP_FROM") or os.getenv("SMTP_USER") or "teaching-bot@localhost"
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(body)
    for filename, data, mime in attachments or []:
        maintype, subtype = mime.split("/", 1)
        msg.add_attachment(data, maintype=maintype, subtype=subtype, filename=filename)
    return msg


def send_email(to: str, subject: str, body: str,
               attachments: list[tuple[str, bytes, str]] | None = None,
               confirmed: bool = False) -> str:
    """Send and return a short status string. Raises EmailError on any failure."""
    if not confirmed:
        raise EmailError("Refusing to send: the user has not confirmed the preview.")
    if not is_valid_email(to):
        raise EmailError(f"Invalid recipient email: {to!r}")
    msg = build_message(to.strip(), subject, body, attachments)

    if os.getenv("EMAIL_DRY_RUN", "0") == "1":
        outbox = Path(os.getenv("LOG_DIR", "logs")) / "outbox"
        outbox.mkdir(parents=True, exist_ok=True)
        f = outbox / f"{int(time.time())}_{to.replace('@', '_at_')}.eml"
        f.write_bytes(bytes(msg))
        return f"DRY RUN: email saved to {f}"

    host = os.getenv("SMTP_HOST")
    user = os.getenv("SMTP_USER")
    password = os.getenv("SMTP_PASSWORD")
    port = int(os.getenv("SMTP_PORT", "587"))
    if not (host and user and password):
        raise EmailError("SMTP is not configured (set SMTP_HOST, SMTP_USER, SMTP_PASSWORD in .env).")
    ctx = ssl.create_default_context()
    try:
        if port == 465:
            with smtplib.SMTP_SSL(host, port, context=ctx, timeout=30) as s:
                s.login(user, password)
                s.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=30) as s:
                s.starttls(context=ctx)
                s.login(user, password)
                s.send_message(msg)
    except smtplib.SMTPAuthenticationError as e:
        raise EmailError("SMTP authentication failed (for Gmail use an App Password).") from e
    except (smtplib.SMTPException, OSError) as e:
        raise EmailError(f"Email sending failed: {e.__class__.__name__}: {e}") from e
    return f"Email sent to {to}"
