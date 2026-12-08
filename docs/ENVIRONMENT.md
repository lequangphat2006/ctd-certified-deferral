\# Environment Specification



To ensure exact reproducibility, the following software versions are pinned in `requirements.txt`.



\## Hardware

\- \*\*Training Environment:\*\* Kaggle Notebooks (2x NVIDIA T4 GPUs, 16GB VRAM each)

\- \*\*Evaluation/Phase 0 Environment:\*\* Local CPU (Windows 11, Python 3.12)



\## Software Versions (Frozen)

\- Python: 3.10+ (Kaggle default) / 3.12 (Local)

\- NumPy: 1.26.4 (Avoids NumPy 2.0 breaking changes)

\- PyTorch: 2.2.2

\- Transformers: 4.40.1

\- Datasets: 2.19.0

\- Scikit-Learn: 1.4.2

\- SciPy: 1.12.0



\## Note on Kaggle Execution

Kaggle notebooks come pre-installed with many of these libraries. However, to strictly enforce this environment, a `!pip install -r requirements.txt` command is executed at the start of every training session.

