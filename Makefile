.PHONY: install demo benchmark summarize test clean

install:
	pip install -r requirements.txt
	pip install -e .

demo:
	python -m se_research.cli create-demo --out data/demo --samples 12 --duration 2.0

benchmark:
	python -m se_research.cli run --config configs/demo_benchmark.yaml

summarize:
	python -m se_research.cli summarize --metrics results/demo_baseline_benchmark/metrics.csv --out results/demo_baseline_benchmark

test:
	pytest -q

clean:
	rm -rf data/demo results/demo_baseline_benchmark .pytest_cache
