.PHONY: install test demo quick full clean

install:
	python -m venv .venv
	.venv/bin/python -m pip install -r requirements.txt

test:
	python -m pytest -q

demo:
	python demo.py

quick:
	python experiments/paper_experiments.py --quick

full:
	python experiments/paper_experiments.py

clean:
	rm -rf demo_output paper_results results_runs
	find . -name "__pycache__" -type d -exec rm -rf {} +
