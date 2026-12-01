# SPECTRE

Event-driven gameplay analysis and tactical coaching for Apex Legends. The offline pipeline combines calibrated OpenCV HUD extraction, batched vision-language perception, two independent knowledge systems and validated evidence-grounded tactical coaching. This is a research prototype, not a live gameplay assistant.

## Layout

- `spectre/`: pipeline, perception, tactical knowledge, contracts, replay and tests.
- `hud/`: original calibrated 3840 × 1600 HUD templates and configuration.
- `tools/`: calibration and legacy HUD-data utilities.
- `rawCapture/`, `dataset/`: local recordings and HUD data (recordings not distributed).
- `runs/`, `logs/`: generated artifacts, excluded from Git.
- `docs/`: current project documentation (final report pending final experiment).

## Run locally

From the repository root, activate an existing Python environment or create one using `uv venv`; then `uv pip install -r requirements.txt`.

Start the compatible llama.cpp server with a vision-capable model and sufficient context. The tested local configuration is Qwen3.5-35B-A3B Q4_K_M, a 262144-token context, and the OpenAI-compatible endpoint at `http://127.0.0.1:8080/v1`. In a separate terminal run `python -m spectre.knowledge.mcp_server`.

```bash
export SPECTRE_MODEL=$(curl -fsS http://127.0.0.1:8080/v1/models | python -c 'import sys,json; print(json.load(sys.stdin)["data"][0]["id"])')
python -m spectre --help
```

Supply your own calibrated-resolution video and valid timestamps. Example for a 30-second segment (adjust start and duration to your recording):

```bash
SPECTRE_PERCEPTION_RAG=1 SPECTRE_EVIDENCE_THINKING=off SPECTRE_TACTICAL_THINKING=off SPECTRE_EVIDENCE_FORMAT=compact python -u -m spectre --video rawCapture/p1ToD4.mp4 --extract --start 1485 --duration 30 --fps 5 --batch-size 50 --overlap 13 --width 1280 --context-size 262144 --visual-max-tokens 4096 --max-tokens 20000 --timeout 3600
```

Results are written to `runs/gameplay_*/result/`. The final report is validated independently of the raw model candidate. Context admission may reject a long segment; the system does not guarantee correctness or full-match support.

## Verification

```bash
python tools/check_hud_assets.py
python -m spectre.tests.integration
python -m spectre.tests.evaluate
```

The integration and evaluation fixtures do not establish live gameplay accuracy. Historical experiments and previous assignment drafts were archived outside the repository, not rewritten. This README is a migration baseline; the final submission documentation and launcher are separate deliverables.
