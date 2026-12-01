PYTHON ?= python3
PYTHONPATH := src
export PYTHONPATH

.PHONY: help install test test-factory preflight fat fat-fine fat-dex fat-fast serve paper

help:
	@echo "dynagraph factory & research targets:"
	@echo "  make install       Install editable package with dev dependencies"
	@echo "  make test          Run full pytest suite"
	@echo "  make test-factory  Run factory runtime, safety, HIL, and API tests"
	@echo "  make preflight     Run workcell pre-shift preflight check"
	@echo "  make fat           Run full MuJoCo Factory Acceptance Test (probe + arms)"
	@echo "  make fat-fine      Run 15-cell multi-arm Fine Manipulation FAT (10 seeds)"
	@echo "  make fat-dex       Run 8-cell G1 Dex3-1 SOTA Dexterous Humanoid FAT (sync + RoboDyna async)"
	@echo "  make fat-fast      Run fast probe-only FAT (4 seeds)"
	@echo "  make serve         Start HTTP/JSON MES/SCADA control-plane server"
	@echo "  make paper         Build paper PDF with tectonic"

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest -q

test-factory:
	$(PYTHON) -m pytest -q tests/test_factory.py

preflight:
	$(PYTHON) -m physmem.cli factory preflight --config configs/factory_cell.yaml

fat:
	$(PYTHON) -m physmem.cli factory fat --seeds 8 --workers 4 --out results/factory

fat-fine:
	$(PYTHON) -m physmem.cli factory fat --suite fine --seeds 10 --workers 8 --out results/factory/fine

fat-dex:
	$(PYTHON) -m physmem.cli factory fat --suite dexterous --seeds 8 --workers 8 --out results/factory/dexterous

fat-fast:
	$(PYTHON) -m physmem.cli factory fat --probe-only --seeds 4 --out results/factory

serve:
	$(PYTHON) -m physmem.cli factory serve --config configs/factory_cell.yaml --host 0.0.0.0 --port 8080

paper:
	$(MAKE) -C paper
