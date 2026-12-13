"""Tool 4: logging / status / agent traces.

Every agent step writes one JSON line to logs/trace_<chat_id>.jsonl:
  {"ts":..., "run_id":..., "step":"concept_map", "status":"ok", "seconds":3.2, "detail":{...}}
`/status` reads the in-memory tail; `dashboard.py` renders the JSONL files to HTML.
"""
from __future__ import annotations

import json
import logging
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

LOG_DIR = Path(os.getenv("LOG_DIR", "logs"))

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("teaching-bot")
# python-telegram-bot / httpx log every poll at INFO, which also leaks the bot token URL
for _name in ("httpx", "httpx2", "httpcore", "httpcore2", "primp", "telegram.ext"):
    logging.getLogger(_name).setLevel(logging.WARNING)


@dataclass
class Tracer:
    chat_id: int | str
    run_id: str = field(default_factory=lambda: time.strftime("%Y%m%d-%H%M%S"))
    events: list[dict] = field(default_factory=list)

    @property
    def path(self) -> Path:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        return LOG_DIR / f"trace_{self.chat_id}.jsonl"

    def event(self, step: str, status: str = "ok", seconds: float | None = None, **detail):
        ev = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "run_id": self.run_id, "step": step,
              "status": status, "seconds": round(seconds, 2) if seconds is not None else None,
              "detail": detail}
        self.events.append(ev)
        log.info("[%s] %s %s %s", self.chat_id, step, status, detail if status != "ok" else "")
        try:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        except OSError:
            pass
        return ev

    @contextmanager
    def step(self, name: str, **detail):
        t0 = time.perf_counter()
        try:
            yield
        except Exception as e:
            self.event(name, "error", time.perf_counter() - t0, error=f"{e.__class__.__name__}: {e}", **detail)
            raise
        else:
            self.event(name, "ok", time.perf_counter() - t0, **detail)

    def summary(self, last: int = 12) -> str:
        if not self.events:
            return "no agent steps yet"
        lines = []
        for ev in self.events[-last:]:
            mark = {"ok": "✅", "error": "❌", "warn": "⚠️"}.get(ev["status"], "•")
            secs = f" {ev['seconds']}s" if ev["seconds"] is not None else ""
            extra = ev["detail"].get("error") or ev["detail"].get("note") or ""
            lines.append(f"{mark} {ev['step']}{secs} {extra}".rstrip())
        return "\n".join(lines)

    def total_seconds(self) -> float:
        return round(sum(e["seconds"] or 0 for e in self.events if e["run_id"] == self.run_id), 1)
