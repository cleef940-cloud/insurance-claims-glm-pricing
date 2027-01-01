# Kaggle

`kernel-metadata.json` is set up for the Kaggle API.

1. Replace `KAGGLE_USERNAME` with your Kaggle username.
2. Copy `notebooks/analysis.ipynb` into this folder, or point `code_file` at the notebook.
3. Push with `kaggle kernels push -p kaggle`.

The notebook downloads `freMTPL2freq` and `freMTPL2sev` from OpenML when internet is enabled. You can also attach [freMTPL2 - French Motor TPL Insurance Claims Data](https://www.kaggle.com/datasets/karansarpal/fremtpl2-french-motor-tpl-insurance-claims); the notebook will use those CSVs if they are present under `/kaggle/input`.
