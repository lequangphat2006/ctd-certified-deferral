# Environment

| Where | What runs there | Setup |
|---|---|---|
| Windows 11 PC (CPU, Python 3.12) | unit tests, smoke test, Phase 0, split audit, P0.7, P0.7b, P0.8 freeze, Phase 2, report | `scripts\windows\setup_env.ps1` (installs `requirements.txt`) |
| Kaggle (2x T4, internet on) | P0.1, P0.2 (needs internet), P0.4 / Phase 1 training | notebooks in `kaggle_code\`; preinstalled libraries, see `requirements-kaggle.txt` |

The earlier file claimed numpy 1.26.4 / torch 2.2.2 while `requirements.txt` pinned other versions; that contradiction is removed.
Exact versions of the machine that produced logits are stored in every `seedNN.meta.json`; each P0.7 run writes `*.RUN_INFO.json` with Python,
platform, numpy version, logits hashes and temperatures. Phase 0 stored cells were reproduced bit-for-bit with numpy 2.5 / scipy 1.18.
