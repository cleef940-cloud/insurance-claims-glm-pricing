PYTHON ?= python3

.PHONY: data analysis notebook clean

data:
	$(PYTHON) scripts/download_data.py

analysis: data
	$(PYTHON) scripts/run_analysis.py

notebook: data
	$(PYTHON) -m jupyter nbconvert --execute --to notebook --inplace notebooks/analysis.ipynb

clean:
	rm -rf outputs figures/*.png
