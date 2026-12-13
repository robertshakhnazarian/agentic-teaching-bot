"""Bonus: compare backends (e.g. vLLM vs llama.cpp) on latency and output quality.

    python eval/bench_backends.py examples/sample_slides.pdf \
        --backend vllm=http://localhost:8000/v1=Qwen/Qwen2.5-7B-Instruct \
        --backend llamacpp=http://localhost:8080/v1=qwen2.5-7b-instruct-q4_k_m \
        --runs 2

Writes eval/results.md with one row per (backend, run). Quality metrics are automatic:
auto-check issues before/after revision, grounding ratio, #objectives, #exercises, #verified links.
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import llm_backend  # noqa: E402
from agents import orchestrator as orch  # noqa: E402


def run_once(slides, backend, args):
    llm_backend.set_backend(backend)
    s = orch.Session(chat_id=f"bench_{backend.name}")
    s.params = orch.Params(args.duration, args.audience, args.language, "bench@example.com")
    orch.ingest(s, slides)
    calls0, secs0, tok0 = backend.calls, backend.total_seconds, backend.total_completion_tokens
    t0 = time.perf_counter()
    orch.run_plan(s)
    wall = time.perf_counter() - t0
    toks = backend.total_completion_tokens - tok0
    llm_secs = backend.total_seconds - secs0
    p = s.plan
    return {"backend": backend.name, "model": backend.model, "wall_s": round(wall, 1),
            "llm_calls": backend.calls - calls0, "gen_tokens": toks,
            "tok_per_s": round(toks / llm_secs, 1) if llm_secs else 0,
            "issues_before": len(p.get("auto_issues_before", [])),
            "issues_after": len(p.get("auto_issues_after", [])),
            "grounded_ratio": s.grounding["grounded_ratio"],
            "objectives": len(p.get("learning_objectives", [])), "exercises": len(p.get("exercises", [])),
            "links": len(s.resources)}, s.markdown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slides")
    ap.add_argument("--backend", action="append", required=True, help="name=base_url=model")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--duration", type=int, default=90)
    ap.add_argument("--audience", default="4th-year Data Science and Computer Science undergraduates, AUA College of Science and Engineering")
    ap.add_argument("--language", default="English")
    args = ap.parse_args()

    rows = []
    out_dir = Path(__file__).parent
    for spec in args.backend:
        name, url, model = spec.split("=", 2)
        be = llm_backend.OpenAICompatibleBackend(base_url=url, model=model, name=name)
        for r in range(args.runs):
            row, md = run_once(args.slides, be, args)
            rows.append(row)
            (out_dir / f"output_{name}_{r + 1}.md").write_text(md, encoding="utf-8")
            print(row, flush=True)

    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    by = {}
    for r in rows:
        by.setdefault(r["backend"], []).append(r["wall_s"])
    lines += ["", "Mean wall-clock per package: " +
              ", ".join(f"{k}: {statistics.mean(v):.1f}s" for k, v in by.items())]
    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
