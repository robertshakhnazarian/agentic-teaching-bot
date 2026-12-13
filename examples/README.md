# Examples

* `sample_slides.pdf`: a 12-slide test lecture on attention and Transformers. Regenerate it with `python examples/make_sample_slides.py`.
* `sample_output.md` (and `.html`): the package generated from a real lecture by the local model, then manually reviewed and corrected. Regenerating it produces a fresh model draft; review factual claims and calculations before using or submitting it. To regenerate it, start the LLM and run:

```bash
bash scripts/make_sample.sh examples/real_slides/RAG.pdf
```

  It uses 75 minutes and the audience "4th-year Data Science and Computer Science undergraduates, AUA College of Science and Engineering".
* `sample_output_run1..4.md`: earlier development runs, kept for the report. They were made with the audience set to 3rd year by mistake.
* `real_slides/RAG.pdf`: DS 233 Lecture 9 (RAG) from Moodle. It is git-ignored on purpose, because it is the lecturer's material.
