# Data

French Motor Third-Party Liability claims, distributed as `freMTPL2freq` and `freMTPL2sev`.

| File | OpenML | Rows (as loaded) | Contents |
| --- | --- | --- | --- |
| `fremtpl2freq.parquet` | [41214](https://www.openml.org/d/41214) | 678,013 policies | Exposure, claim counts, rating factors |
| `fremtpl2sev.parquet` | [41215](https://www.openml.org/d/41215) | 26,639 claims | Claim amounts keyed by policy ID |

Source: CASdatasets (Dutang and Charpentier, 2018), originally from an unknown private French motor insurer, covering roughly 2011-2013. OpenML lists both tables as CC0.

Download from the public OpenML parquet URLs:

```bash
python scripts/download_data.py
```

The analysis notebook reads the same URLs directly, so a local copy is optional. On Kaggle you can instead attach [freMTPL2 - French Motor TPL Insurance Claims Data](https://www.kaggle.com/datasets/karansarpal/fremtpl2-french-motor-tpl-insurance-claims) and the notebook will use those CSVs if they are present under `/kaggle/input`.
