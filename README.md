# SPECTRE

Offline, visual-only Apex Legends tactical coaching. SPECTRE combines a calibrated OpenCV HUD extractor, a batched vision-language evidence agent, separate perception and tactical knowledge retrieval, and a validated tactical report. It is a research prototype; it does not interact with the live game or process audio.

## Requirements

- Linux, Python 3 with `uv` (or an equivalent Python environment), NumPy, scikit-learn and OpenCV; dependencies listed in `requirements.txt`.
- A vision-capable llama.cpp server exposing the OpenAI-compatible API, JSON schema generation and tokenization endpoints. Tested locally with Qwen3.5-35B-A3B GGUF Q4_K_M and a compatible vision projector.
- The live gameplay path needs a recording with the calibrated 3840 x 1600 HUD layout, including the original HUD template assets under `hud/`. Raw recordings and model weights are not tracked in Git.
- Tested hardware: Ryzen 7 5800X, 32 GB RAM, Radeon RX 7800 XT 16 GB VRAM. Other backends and smaller models are not validated by the recorded experiments. Long-context inference can be slow.

## Install and verify (no GPU required for fixtures)

From the cloned repository root:

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
python tools/check_hud_assets.py
python -m spectre.tests.integration
python -m spectre.tests.evaluate
python -m spectre.tests.evaluate_final
```

The fixture suites start temporary MCP services and exercise contracts, retrieval, failure injection and deterministic orchestration. They use simulated model responses and do not establish gameplay accuracy. The final architecture suite had 18/18 passing cases including 11 adversarial cases; the earlier suite passed 25/25. Results are saved under `runs/`. Avoid starting another evaluation concurrently on the same repository.

## Live analysis

**Terminal 1: model server.** Use a compatible llama.cpp build for your hardware. With the tested AMD configuration, from the llama.cpp checkout:

```bash
./build/bin/llama-server -hf unsloth/Qwen3.5-35B-A3B-GGUF:Q4_K_M --cpu-moe -ngl all -c 262144 -ctk q8_0 -ctv q8_0 -fa on --context-shift --jinja --parallel 1 --host 127.0.0.1 --port 8080
```

Make sure the server has a compatible multimodal projector loaded and can accept image inputs. The tested model is large; model downloads and compilation are outside this repository. For other systems, adjust device offload to suit the available hardware. Keep the endpoints local; authentication and production rate limiting are not implemented.

**Terminal 2: tactical knowledge service.** From the repository root in the installed environment:

```bash
python -m spectre.knowledge.mcp_server
```

**Terminal 3: analysis.** From the repository root in the installed environment:

```bash
mkdir -p logs
export SPECTRE_MODEL=$(curl -fsS http://127.0.0.1:8080/v1/models | python -c 'import sys,json; print(json.load(sys.stdin)["data"][0]["id"])')
python -m spectre --help
```

Supply your own video filename and timestamp. For a quick live smoke test, use an eight-second gameplay excerpt at the calibrated original resolution. This is a recommended smaller workload, not a separately measured benchmark:

```bash
SPECTRE_PERCEPTION_RAG=1 SPECTRE_SHOW_REASONING=1 SPECTRE_EVIDENCE_THINKING=off SPECTRE_TACTICAL_THINKING=off SPECTRE_EVIDENCE_FORMAT=compact python -u -m spectre --video rawCapture/demo.mp4 --extract --start 0 --duration 8 --fps 5 --batch-size 50 --overlap 13 --width 1280 --context-size 262144 --visual-max-tokens 4096 --max-tokens 20000 --timeout 3600 2>&1 | tee logs/demo.txt
```

The video must exist at `rawCapture/demo.mp4` or the path must be replaced. The evaluated 30-second workload used the same sampling parameters with `--start 1485 --duration 30` on the author's recording. The 120-second scalability workload used `--start 1080 --duration 120`. At 256K the latter is expected to be rejected at the tactical context gate rather than silently truncated.

## Outputs and recovery

Inspect the run's `result/evidence.json`, `result/retrieval.json`, `result/report.json` and available traces. `ok`, `partial` and `failed` distinguish validated completion, degradation and withheld coaching. Unknowns and confidence estimates are not ground truth. The raw model candidate may differ from the final report.

For the saved 120-second evidence, the author recovered tactical generation by restarting the same server with `-c 786432 --rope-scaling yarn --rope-scale 3 --yarn-orig-ctx 262144` in place of `-c 262144`, leaving the other arguments unchanged. This is a measured research configuration, not a recommended default for short clips; quality equivalence was not established. With the new server running and `SPECTRE_MODEL` set as above:

```bash
SPECTRE_SHOW_REASONING=1 SPECTRE_TACTICAL_THINKING=off python -u -m spectre.replay_tactical --run runs/gameplay_1e16bcc17d72 --format compact --context-size 786432 --max-tokens 20000 --timeout 3600 --out runs/fight4_yarn_768k
```

Use an existing completed evidence run on your machine and a new output directory. The exact example run ID is from the author's experiment and is not expected to exist in a fresh clone. Replay reuses saved evidence and retrieval unless `--refresh-retrieval` is requested; no new vision inference is necessary. The large replay completed with a `partial` report: both saved evidence and retrieval were `ok`, but final validation omitted one candidate event due to invalid fields or references and retained one event and two recommendations. Missing audio and intermittent visual samples limit certainty; citation validity does not guarantee tactical correctness.

## Repository layout

- `spectre/`: agents, orchestration, contracts, compact evidence, replay, CLI.
- `spectre/perception/`: bounded local visual reference retrieval and generation guard.
- `spectre/knowledge/`: versioned corpus, policy, local retrieval index and read-only MCP server.
- `spectre/tests/`: regression, integration, adversarial evaluation and failure injection.
- `hud/`: calibrated templates and configuration.
- `tools/`: HUD verification and migration utilities.
- `reports/`: final LaTeX/PDF design record and selected evaluation evidence.
- `docs/`: documentation and submission checklist.
- `runs/`, `logs/`, `rawCapture/`, `dataset/`: local artifacts and inputs; large runtime data excluded from Git.

Limitations: intermittent visual samples, uncalibrated confidence, incomplete UI recognition, no audio or external game state, patch-sensitive references and increasing tactical context volume. The semantic validator covers specific failure classes, not general truth. Full-match inference, production deployment and independently labeled gameplay accuracy are not established.

## GitHub Repository

https://github.com/tanzeelurrrehman/spectre

## Final Project Materials

- [Recorded presentation](https://youtu.be/yrFv-aFWs_E)
- [Final technical report](reports/SPECTRE_Final_Report.pdf)
- [Evaluation suite](reports/SPECTRE_Eval_Suite.json)
