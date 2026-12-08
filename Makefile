# Usage: make help
PY ?= python3
export PYTHONPATH := src

help:
	@echo "make setup          install requirements"
	@echo "make test           unit tests (about 3 s)"
	@echo "make phase0-quick   sanity + H1 + H2 into results/phase0_rerun (about 40 s)"
	@echo "make verify         recompute stored cells and compare bit-for-bit"
	@echo "make report         rebuild the Phase 0 report and figure from results/phase0"
	@echo "make phase0-cells   rerun all 48 cells into results/phase0_rerun (about 25 min on 1 CPU; slow)"
	@echo "make scaling        rerun the scaling and cost-effect studies (about 4 min)"

setup:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m unittest discover -s tests -v

phase0-quick:
	CTD_OUT=results/phase0_rerun $(PY) -m ctd.phase0 sanity
	CTD_OUT=results/phase0_rerun $(PY) -m ctd.phase0 h1
	CTD_OUT=results/phase0_rerun $(PY) -m ctd.phase0 h2

verify:
	$(PY) -m ctd.phase0 verify --world K7 --cell-index 7 --reps 3 --results-dir results/phase0 --eps-method cluster
	$(PY) -m ctd.phase0 verify --world K77 --cell-index 3 --reps 2 --results-dir results/phase0 --eps-method cluster
	$(PY) -m ctd.phase0 verify --world K7 --cell-index 7 --reps 3 --results-dir results/phase0_pre_A004 --eps-method row
	$(PY) -m ctd.phase0 verify --world K77 --cell-index 3 --reps 2 --results-dir results/phase0_pre_A004 --eps-method row

report:
	CTD_OUT=results/phase0 $(PY) -m ctd.phase0 report > /dev/null

phase0-cells:
	CTD_OUT=results/phase0_rerun $(PY) -m ctd.phase0 sanity > /dev/null
	CTD_OUT=results/phase0_rerun $(PY) -m ctd.phase0 h1
	CTD_OUT=results/phase0_rerun $(PY) -m ctd.phase0 h2
	for i in 0 1 2; do CTD_OUT=results/phase0_rerun $(PY) -m ctd.phase0 cells --world K7 --reps 100 --only-part $$i/3; done
	for i in 0 1; do CTD_OUT=results/phase0_rerun $(PY) -m ctd.phase0 cells --world K77 --reps 40 --only-part $$i/2; done
	CTD_OUT=results/phase0_rerun $(PY) -m ctd.phase0 report > /dev/null

scaling:
	$(PY) -m ctd.scaling grid --out results/phase0_rerun/scaling.json
	$(PY) -m ctd.scaling diagnose --out results/phase0_rerun/cost_effect.json
