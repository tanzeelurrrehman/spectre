# SPECTRE — reproduction and submission notes

These notes accompany the final LaTeX report. They do not replace the repository README. Run the Python commands from the repository root (the directory containing `spectre/`), not from `reports/`.

## 1. Build the report

The `.tex` is standalone; all diagrams and tables are in LaTeX. The compiled PDF is five main pages plus one landscape FMA page. Edit `\authorname` to your official name before submission. The report reflects implementation and archived experiments, not unprovided peer feedback.

```bash
cd reports
latexmk -pdf -interaction=nonstopmode -halt-on-error SPECTRE_Final_Report.tex
```

Alternatively run `pdflatex` twice. On Ubuntu, if needed: `sudo apt install latexmk texlive-latex-extra texlive-pictures lmodern`.

## 2. Setup and quick smoke test (no GPU or video)

Use the repository's existing uv environment; if starting fresh:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install numpy scikit-learn opencv-python-headless
mkdir -p logs runs
```

Start a real MCP server in one terminal (no model server needed):

```bash
python -u -m spectre.knowledge.mcp_server --port 8765
```

Run the deterministic one-observation fixture in another terminal:

```bash
python -m spectre.orchestrator --input spectre/sample_segment.json \
  --mode fixture --out "runs/grader_smoke_$(date +%s)"
```

This exercises the evidence/report boundaries and real local HTTP retrieval; it is not a live model inference demonstration. The full video runner additionally requires the original gameplay video and the calibrated `hud/hud_regions.json` and referenced template images. These assets, the root README, model weights and slides are required separately; provide the grader access to the repository assets. The HUD extractor validates calibration against the source video resolution. Do not substitute arbitrary footage without calibration.

## 3. End-to-end model run

Start the knowledge server above. In the llama.cpp checkout, start the exact Qwen3.6 configuration used in the project (compatible llama.cpp build, suitable AMD backend and sufficient host/GPU memory required):

```bash
./build/bin/llama-server -hf unsloth/Qwen3.6-35B-A3B-GGUF:Q4_K_M \
  --cpu-moe -ngl all -c 262144 -ctk q8_0 -ctv q8_0 -fa on \
  --context-shift --jinja --parallel 1 --host 127.0.0.1 --port 8080
```

In the repository root, after the server is ready:

```bash
export SPECTRE_MODEL=$(curl -fsS http://127.0.0.1:8080/v1/models | python -c 'import sys,json; print(json.load(sys.stdin)["data"][0]["id"])')
set -o pipefail
SPECTRE_PERCEPTION_RAG=1 SPECTRE_SHOW_REASONING=1 \
SPECTRE_EVIDENCE_THINKING=off SPECTRE_TACTICAL_THINKING=off \
SPECTRE_EVIDENCE_FORMAT=columnar SPECTRE_COLUMNAR_RLE=1 \
/usr/bin/time -v python -u -m spectre \
  --video rawCapture/p1ToD4.mp4 --extract --start 1080 --duration 120 \
  --fps 5 --batch-size 50 --overlap 13 --width 1280 \
  --context-size 262144 --visual-max-tokens 4096 --max-tokens 20000 \
  --timeout 3600 --out "runs/grader_full_$(date +%s)" \
  2>&1 | tee logs/grader_full.txt
```

For a brief live model smoke run, use a valid short interval in a matching calibrated recording instead of 120 s. Do not label a fixture or a saved result as a fresh model run. The original recorded full run was `runs/gameplay_0119041b41be`.

## 4. Tactical-model comparison

Restart llama-server with the desired model, retain 262144 context and Q8_0 KV cache. For the 4B and 9B, replace the repository ID with `unsloth/Qwen3.5-4B-GGUF:Q4_K_M` or `unsloth/Qwen3.5-9B-GGUF:Q4_K_M` and omit `--cpu-moe`. Refresh `SPECTRE_MODEL` after each restart. Keep the live MCP server running.

```bash
SPECTRE_SHOW_REASONING=1 SPECTRE_TACTICAL_THINKING=off SPECTRE_COLUMNAR_RLE=1 \
/usr/bin/time -v python -u -m spectre.replay_tactical \
  --run runs/gameplay_0119041b41be --refresh-retrieval --format columnar \
  --context-size 262144 --max-tokens 20000 --timeout 3600 \
  --out "runs/grader_replay_$(date +%s)" 2>&1 | tee logs/grader_replay.txt
```

The comparison reuses the saved evidence, not old coaching. With `--refresh-retrieval`, the current MCP corpus is checked against the local corpus hash, knowledge is retrieved anew, and the tactical model is invoked. Replaying does not require video frames. The archived E11/E12/E13 inputs are byte-identical; new runs should check inputs again before claiming a controlled comparison.

```bash
sha256sum runs/E{11_qwen9b,12_qwen4b,13_qwen36}_live_rag29/input.json
python -m spectre.measure_evidence --run runs/gameplay_0119041b41be
```

The measured compression comparison reported in the paper (2.27% additional savings) is from the earlier fixed-evidence run recorded in `logs/E10_evidence_compression_rag29.txt`, not an attribution of all observed token reductions to RLE.

## 5. Evaluation suite and known failures

```bash
python -m spectre.tests.evaluate_final
python -m unittest -v \
  spectre.tests.test_temporal_encoding \
  spectre.tests.test_evidence_columnar \
  spectre.tests.test_evidence_compact \
  spectre.tests.test_tactical_grounding \
  spectre.tests.test_perception_recovery \
  spectre.tests.test_perception_focus \
  spectre.tests.test_rag_upgrade \
  spectre.tests.test_rag_final \
  spectre.tests.test_semantic_update
```

The first runner starts its own separate MCP processes on free loopback ports. The latest archived result is 14/18 (11 adversarial); four legacy tests E02/E03/E08/E09 fail with the changed history/retry interface. The focused nine-module regression suite passed 72/72 on the final implementation. This is not a claim that the entire repository test suite passes. No runtime source was modified to obtain these numbers. The attached JSON gives the original case expectations/results and current regression cases; the text transcript records the actual focused run.

## 6. Evidence map

| Claim | Repository artifact |
|---|---|
| 600 unique frames, 16 windows, actual retry, observed output | `runs/gameplay_0119041b41be/batches/manifest.json`, `logs/E10_qwen36_native_rag29.txt` |
| Evidence and typed outcome limitation | `runs/gameplay_0119041b41be/result/evidence.json`, `candidate_report.json`, `report.json` (same directory) |
| Live HTTP and timing | `runs/gameplay_0119041b41be/result/trace.jsonl`, `metrics.json` |
| Comparison of models | `logs/E11_qwen9b_live_rag29.txt`, `logs/E12_qwen4b_live_rag29.txt`, `logs/E13_qwen36_live_rag29.txt`; corresponding `runs/` directories with `source.json`, `input.json`, `raw_candidate.json`, `candidate_report.json`, `retrieval.json`, `report.json` |
| Fixed-evidence encoding measurement | `logs/E10_evidence_compression_rag29.txt` |
| Historical retrieval evaluation | `logs/retrieval_evaluation.txt`, `spectre/knowledge/retrieval_results.json` (older corpus hash) |
| Current 231-entry corpus and policy | `spectre/knowledge/corpus/`, `index.json`, `manifest.json`, `user_policy.json` |
| Original architecture and injected failures | `runs/final_evaluation_20261206T024333_270703Z/results.json`, `E17_*`, `E18_*`, per-case `.log` files |
| Current focused regression | `reports/SPECTRE_Acceptance_Transcript.txt`, `reports/SPECTRE_Eval_Suite.json` |

## 7. Final submission checklist (final rubric, Dec. 9)

- Repository URL accessible to grader; actual root README with setup, assets and commands (integrate these notes if helpful).
- Final report PDF: architecture sections 4.1–4.5, failure injection report and four-part reflection; five main pages. FMA in the separate landscape appendix, eight rows across four failure categories.
- Separate evaluation suite JSON and repository test code; preserve current failures and observed outputs. Include the original evidence/test artifacts and logs, not just prose.
- Actual presentation slide deck as delivered (PDF/PPTX). Do not revise it after presenting. Add genuine peer feedback to the written report if relevant before final submission; include only feedback actually received.
- Demonstration video(s) only as supplemental material if desired or requested by instructor. Presentation rubric calls for 5 minutes plus Q&A, with any live demo under 60 seconds. Keep the evidence-backed failure central.

No claim of formal expert-labeled tactical accuracy, calibrated confidence, production deployment, or measured peak GPU memory is made. The report is based on the implementation and logged experiments; actual video, HUD templates, repository access and presentation delivery need your final local verification.

## Offline validation diagnosis

From the repository root, run `python reports/SPECTRE_Validator_Diagnosis.py`. This reads the original saved candidates and retrieval results, confirms that the unmodified checker reproduces the archived reports, and normalizes a single observation in memory. No model or MCP server is needed. The JSON transcript is supplied separately; no benchmark or production source is changed.
