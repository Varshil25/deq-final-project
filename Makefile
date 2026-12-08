# Top-level entry points. `make help` lists them.
PY ?= python3

.PHONY: help data gradcheck train-mnist compare phase1 phase2 figures notebook reports check clean

help:
	@echo "make data        download and cache MNIST into data/"
	@echo "make gradcheck   verify the hand-derived gradients (must PASS)"
	@echo "make train-mnist train the NumPy DEQ with both solvers"
	@echo "make compare     run the four-method gradient comparison"
	@echo "make phase1      data + gradcheck + train-mnist, then build Report I"
	@echo "make figures     regenerate the report figures from results/"
	@echo "make notebook    rebuild notebooks/deq_project.ipynb from the source"
	@echo "make reports     build every report PDF"
	@echo "make check       build reports and print page counts vs the limits"
	@echo "make clean       remove build artifacts (keeps data/ and results/)"

data:
	$(PY) scripts/get_mnist.py

gradcheck:
	$(PY) -m deq.gradcheck

train-mnist: data
	$(PY) experiments/train_mnist_numpy.py --solver anderson --epochs 5
	$(PY) experiments/train_mnist_numpy.py --solver fixed_point --epochs 5

compare: data
	$(PY) experiments/compare_gradients.py --epochs 5

phase2: compare figures
	$(MAKE) -C reports report2

phase3:
	$(PY) scripts/get_cifar.py
	$(PY) experiments/verify_torch_deq.py
	$(PY) experiments/train_cifar.py
	$(PY) experiments/ablations.py --what seeds
	$(PY) experiments/ablations.py --what tolerance
	$(PY) experiments/ablations.py --what memory
	$(PY) scripts/make_figures_final.py
	$(MAKE) -C reports final

phase1: gradcheck train-mnist figures
	$(MAKE) -C reports report1

# Figures are committed, so building the reports does not regenerate them.
# Run `make figures` explicitly after new results; it needs the datasets.
figures:
	$(PY) scripts/make_figures.py
	$(PY) scripts/make_figures_report2.py
	$(PY) scripts/make_figures_final.py

# The notebook is assembled from deq/*.py, so it cannot drift from the code.
# --run executes it (~10 min) so a reader sees outputs without running anything.
notebook:
	$(PY) scripts/make_notebook.py --run

reports:
	$(MAKE) -C reports all

check:
	$(MAKE) -C reports check

clean:
	$(MAKE) -C reports clean
	find . -name __pycache__ -type d -exec rm -rf {} +
