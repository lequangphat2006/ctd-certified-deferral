# kaggle_code: notebooks for the Kaggle phases

Logic lives in `../scripts`; the notebooks only locate the project, set parameters and call the scripts. Regenerate them with `python kaggle_code/_make_notebooks.py`.

## One-time setup
1. Zip the project folder (or use the delivered zip) and upload it to Kaggle as a **Dataset** (e.g. name `ctd-code`).
2. New Notebook -> File -> Import Notebook -> choose a file from this folder. Add the dataset as **Input**.
3. Settings: Internet **On** (01, 02, 03), Accelerator **GPU T4 x2** (02, 03 only).

## Order
| Notebook | Phase | Needs | Output zip (Output tab) |
|---|---|---|---|
| 00_setup_check | environment, unit tests, smoke test | - | - |
| 01_data_and_splits | P0.1, P0.2, P0.2b | internet | `ctd_phase01_outputs.zip` (splits + manifest) |
| 02_train_goemotions_k7 | P0.4 (seed 0 first), Phase 1 (10 seeds) | GPU, internet | `ctd_logits_goemotions.zip` |
| 03_train_banking77 | optional secondary | GPU, internet | `ctd_logits_banking77.zip` |
| 04_p07_feasibility | P0.7 | logits as input | `ctd_p07_results.zip` |
| 05_p07b_pool_sweep | P0.7b sensitivity | logits as input | `ctd_p07b_results.zip` |
| 06_phase2_eval_pool | Phase 2 (opens Eval-pool) | valid freeze | `ctd_phase2_results.zip` |

Typical flow: run 00 -> 01 -> 02 with `SEEDS=[0]`, check accuracy -> rerun 02 with `SEEDS=list(range(10))`, split over several sessions if needed (finished seeds are skipped when
the previous output is attached as Input). Download the zips and unpack them into the project folder on your PC; run 04/05 on the PC (`run.ps1 p07`) or on Kaggle CPU.
Do not run 06 before P0.7, A-007/A-008, the literature check and `p08_freeze.py --confirm`.
