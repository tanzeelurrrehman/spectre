# SPECTRE evaluation set (Assignment: Valid Is Not Correct)

This folder contains the instructor's **unmodified evalkit runner** plus an evaluation adapter for **SPECTRE's existing Qwen/llama.cpp tactical reasoning stage**.

## Scope (important)

The included 11 cases are controlled **text/HUD observations** supplied to the same local model used by `analyze.py`. They test whether SPECTRE's reasoning respects Apex-specific mechanics and uncertainties. They **do not** evaluate end-to-end video recognition or frame retrieval. For full multimodal evaluation, attach screenshot evidence using the optional `image_paths` field of a case input or use `output_file` with genuinely generated `analyze.py` outputs; create reference criteria before running those cases.

Cases C01--C07 are normal; C08--C11 are tagged edge. Each case has a preregistered one-sentence criterion, shape checks, and meaning checks. `checks.py` encodes custom Mastiff magazine, knock-versus-wipe, and missing-health properties.

## Run on Ubuntu

1. Start your existing `llama-server` with the same Qwen VLM model and multimodal projector you used for SPECTRE, listening at `127.0.0.1:8080`. No model weights are included.
2. From this evaluation folder run:

```bash
python evalkit.py run --config eval.json
```

If your server uses another endpoint:

```bash
SPECTRE_VLM_URL=http://127.0.0.1:8081/v1/chat/completions python evalkit.py run --config eval.json
```

The kit writes `runs/<UTC timestamp>/results.md`, `results.csv`, `manifest.json` and per-case traces. Review output correctness manually as well: lexical/custom checks cannot fully judge tactical quality. Submit/commit the actual run folder, not fabricated or hypothetical pass rates.

### Git note

Do not ignore `evaluation/runs/` if committing final evaluator output. These case outputs may contain user-generated content; review before publishing.

## Final Evaluation Results

SPECTRE's tactical reasoning component was evaluated on 11 predefined Apex Legends scenarios, including seven normal cases and four edge cases. The system achieved a **shape validity rate of 90.9% (10/11; 95% Wilson CI: 62–98%)** and a **semantic correctness rate of 81.8% (9/11; 95% Wilson CI: 52–95%)**. Meaning checks passed for **6/7 normal cases (85.7%; 95% CI: 49–97%)** and **3/4 edge cases (75.0%; 95% CI: 30–95%)**. In case C04, the model produced structurally valid JSON but incorrectly interpreted an enemy knockdown as a confirmed squad wipe; the custom knock-versus-wipe meaning check identified this error. In case C08, the model exhausted its 32,768-token generation budget without producing a final answer, demonstrating an inference reliability failure. These results characterize SPECTRE's structured-observation tactical reasoning, not its end-to-end video analysis accuracy.

### Reproducibility

The reported results are preserved in:

`runs/20261104T202948_572625Z/`

The final run used the Qwen model through llama.cpp, with a maximum generation budget of 32,768 tokens. The run contains per-case outputs, check results, latency measurements, and the evaluation summary.