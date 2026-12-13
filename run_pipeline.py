"""Run the whole agent workflow from the command line (no Telegram needed).

Used to produce examples/sample_output.md and for the latency measurements:

    python run_pipeline.py examples/sample_slides.pdf --duration 90 \
        --audience "4th-year Data Science and Computer Science undergraduates, AUA College of Science and Engineering" --language English \
        --email you@example.com --out examples/sample_output.md [--send]

--send emails the package (respects EMAIL_DRY_RUN) after you confirm with 'y' in the terminal.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import llm_backend
from agents import orchestrator as orch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slides")
    ap.add_argument("--duration", type=int, default=75)
    ap.add_argument("--audience", default="4th-year Data Science and Computer Science undergraduates, AUA College of Science and Engineering")
    ap.add_argument("--language", default="English")
    ap.add_argument("--email", default="instructor@example.com")
    ap.add_argument("--out", default="examples/sample_output.md")
    ap.add_argument("--send", action="store_true")
    a = ap.parse_args()

    s = orch.Session(chat_id="cli")
    s.params = orch.Params(a.duration, a.audience, a.language, a.email)
    t0 = time.perf_counter()
    print(orch.ingest(s, a.slides))
    md = orch.run_plan(s, progress=lambda m: print(m, flush=True))
    total = time.perf_counter() - t0
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(md)
        f.write(f"\n---\n\n### Email preview\n\n**Subject:** {s.email_subject}\n\n{s.email_body}\n")
    out = Path(a.out)
    out.with_suffix(".html").write_text(orch.to_html(out.read_text(encoding="utf-8")), encoding="utf-8")
    be = llm_backend.get_backend()
    stats = {"total_seconds": round(total, 1), "llm_calls": getattr(be, "calls", None),
             "llm_seconds": round(getattr(be, "total_seconds", 0), 1),
             "completion_tokens": getattr(be, "total_completion_tokens", None),
             "backend": getattr(be, "name", "?"), "model": getattr(be, "model", "?"),
             "machine": f"{platform.system()} {platform.machine()}",
             "steps": [(e["step"], e["seconds"], e["status"]) for e in s.tracer.events]}
    print(json.dumps(stats, indent=1))
    print(f"\nWrote {a.out}")
    if a.send:
        print("\n--- EMAIL PREVIEW ---\nTo:", a.email, "\nSubject:", s.email_subject, "\n\n", s.email_body)
        if input("\nSend this email? [y/N] ").strip().lower() == "y":
            orch.approve(s)
            print(orch.send(s))
        else:
            print("Not sent.")


if __name__ == "__main__":
    sys.exit(main())
