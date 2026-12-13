"""Deterministic stand-ins for the LLM and the search engine, so the workflow
logic can be tested offline (no GPU, no network)."""
import json

from tools.web_search import SearchResult


class FakeLLM:
    name, model = "fake", "fake-model"

    def __init__(self, broken_plan_timing=True, fail_on: str | None = None, garbage_first=False):
        self.calls = 0
        self.total_seconds = 0.0
        self.total_completion_tokens = 0
        self.broken_plan_timing = broken_plan_timing
        self.fail_on = fail_on
        self.garbage_first = garbage_first
        self.prompts = []

    def health(self):
        return True

    def generate(self, messages, temperature=0.3, max_tokens=1024):
        self.calls += 1
        u = messages[-1]["content"]
        self.prompts.append(u)
        if self.fail_on and self.fail_on in u:
            from llm_backend import LLMError
            raise LLMError("simulated backend failure")
        if self.garbage_first and self.calls == 1:
            return "Sure! Here is the summary you asked for, hope it helps."
        if u.startswith("That was not valid JSON"):
            u = messages[-3]["content"]
        if "summarize this part" in u or "Merge them" in u:
            return json.dumps({"summary": "The lecture introduces attention and the Transformer.",
                               "key_points": [{"point": "Seq2seq has a bottleneck", "slides": [2]},
                                              {"point": "Scaled dot-product attention", "slides": [5, 99]}]})
        if "concept map" in u:
            return "```json\n" + json.dumps({
                "lecture_title": "Attention and the Transformer",
                "concepts": [{"name": "Scaled dot-product attention", "description": "softmax(QK^T/sqrt(d_k))V",
                              "slides": [5, 6]},
                             {"name": "Multi-head attention", "description": "parallel heads", "slides": [8]},
                             {"name": "Positional encoding", "description": "order information", "slides": ["S9"]}],
                "prerequisites": ["linear algebra", "softmax"], "relations": []}) + "\n```"
        if "planning ONE class session" in u:
            minutes = [5, 30, 20, 15, 10] if self.broken_plan_timing else [5, 25, 20, 30, 10]
            return json.dumps({
                "title": "Attention and the Transformer",
                "learning_objectives": ["Explain why attention removes the seq2seq bottleneck",
                                        "Compute scaled dot-product attention by hand",
                                        "Compare encoder-only and decoder-only models"],
                "plan": [
                    {"minutes": minutes[0], "activity": "Hook", "type": "intro",
                     "content": "Recap seq2seq bottleneck fixed-size vector", "slides": [2]},
                    {"minutes": minutes[1], "activity": "Scaled dot-product attention", "type": "lecture",
                     "content": "Queries keys values softmax scaling sqrt d_k", "slides": [4, 5]},
                    {"minutes": minutes[2], "activity": "Worked example", "type": "example",
                     "content": "Compute attention weights for the cat sat", "slides": [6, 42]},
                    {"minutes": minutes[3], "activity": "Pair exercise", "type": "exercise",
                     "content": "Students compute attention by hand", "slides": [6]},
                    {"minutes": minutes[4], "activity": "Recap", "type": "recap",
                     "content": "Summarize multi-head attention and positional encoding", "slides": [12]}],
                "exercises": [{"title": "Attention by hand",
                               "instructions": "Given q and three keys compute softmax scores",
                               "expected_answer": "[0.14, 0.57, 0.29]", "minutes": 15, "slides": [6]}],
                "examples": [{"concept": "attention", "example": "the cat sat"}],
                "recap": "Attention = weighted sum of values.", "homework": "Read Vaswani et al. 2017"})
        if "search queries" in u:
            return json.dumps({"queries": ["scaled dot-product attention tutorial", "transformer illustrated"]})
        if "Search results (numbered)" in u:
            return json.dumps({"selected": [
                {"index": 0, "related_concept": "Transformer", "why": "Original paper"},
                {"index": 1, "related_concept": "Attention", "why": "Visual explanation"},
                {"index": 77, "related_concept": "x", "why": "hallucinated index must be ignored"}]})
        if "strict reviewer" in u:
            plan = json.loads(u.split("Draft plan (JSON):\n", 1)[1].split("\n\nAutomatic checks")[0])
            plan["review_notes"] = ["Kept timing; clarified exercise."]
            return json.dumps(plan)
        if "concept-check question" in u:
            return json.dumps({"question": "Why divide by sqrt(d_k)?", "answer": "To keep softmax gradients large"})
        if "solve it ON PAPER" in u:
            return json.dumps({"title": "Attention by hand", "instructions": "q=[1,0]; keys [0,1],[2,0],[1,1]; d_k=2. "
                               "Compute the softmax attention weights.", "expected_answer": "[0.14, 0.57, 0.29]"})
        if "email body" in u:
            return ("Dear colleague,\n\nPlease find the teaching package for 'Attention and the Transformer' "
                    "below.\n\nBest regards,\nAUA NLP Teaching Assistant Bot")
        return "{}"


FAKE_RESULTS = [
    SearchResult("Attention Is All You Need", "https://arxiv.org/abs/1706.03762",
                 "The Transformer, based solely on attention mechanisms, multi-head attention", "fake"),
    SearchResult("The Illustrated Transformer", "https://jalammar.github.io/illustrated-transformer/",
                 "Visual guide to self-attention, queries keys values and the transformer encoder", "fake"),
    SearchResult("Transformer (deep learning) - Wikipedia",
                 "https://en.wikipedia.org/wiki/Transformer_(deep_learning)",
                 "Transformer architecture with multi-head attention and positional encoding", "fake"),
    SearchResult("Silicon Valley season 3", "https://en.wikipedia.org/wiki/Silicon_Valley_season_3",
                 "Third season of the HBO comedy television series", "fake"),  # off-topic: must be dropped
    SearchResult("CS224N Lecture notes", "https://web.stanford.edu/class/cs224n/",
                 "Stanford NLP course: self-attention and transformers lecture", "fake"),
]
