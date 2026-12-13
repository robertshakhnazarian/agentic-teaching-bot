"""Bonus: tiny static dashboard for inspecting agent traces.

    python dashboard.py            # writes logs/dashboard.html from logs/trace_*.jsonl
"""
import html
import json
import os
from collections import defaultdict
from pathlib import Path

LOG_DIR = Path(os.getenv("LOG_DIR", "logs"))


def build() -> Path:
    runs = defaultdict(list)
    for f in sorted(LOG_DIR.glob("trace_*.jsonl")):
        chat = f.stem.removeprefix("trace_")
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            runs[(chat, ev.get("run_id"))].append(ev)

    rows = []
    for (chat, run), evs in sorted(runs.items(), key=lambda kv: kv[0][1] or "", reverse=True):
        total = sum(e.get("seconds") or 0 for e in evs)
        errs = sum(e["status"] == "error" for e in evs)
        body = "".join(
            f"<tr class='{e['status']}'><td>{html.escape(e['ts'])}</td><td>{html.escape(e['step'])}</td>"
            f"<td>{e['status']}</td><td>{e.get('seconds') or ''}</td>"
            f"<td><code>{html.escape(json.dumps(e.get('detail', {}), ensure_ascii=False)[:400])}</code></td></tr>"
            for e in evs)
        rows.append(f"<details><summary>chat {html.escape(chat)} · run {html.escape(str(run))} · "
                    f"{len(evs)} steps · {total:.1f}s · {errs} errors</summary>"
                    f"<table><tr><th>time</th><th>step</th><th>status</th><th>s</th><th>detail</th></tr>"
                    f"{body}</table></details>")
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Agent traces</title>
<style>body{{font-family:system-ui;margin:2rem;max-width:1100px}}table{{border-collapse:collapse;width:100%;margin:.5rem 0 1.5rem}}
td,th{{border-bottom:1px solid #ddd;padding:4px 8px;text-align:left;font-size:13px;vertical-align:top}}
tr.error{{background:#fde8e8}}tr.warn{{background:#fff6dc}}summary{{cursor:pointer;padding:6px 0;font-weight:600}}
code{{font-size:12px;white-space:pre-wrap}}</style></head><body><h1>Agent traces</h1>
{''.join(rows) or '<p>No traces yet.</p>'}</body></html>"""
    out = LOG_DIR / "dashboard.html"
    LOG_DIR.mkdir(exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


if __name__ == "__main__":
    print(f"wrote {build()}")
