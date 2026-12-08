# Wine Regression — White Wine Alcohol Prediction

Predict the alcohol content of white wine from its physicochemical properties
using the UCI Wine Quality dataset and PyCaret 4.0.

## Overview

Isolates 4,898 white wine samples and uses ten chemical features — acidity,
residual sugar, chlorides, sulphur dioxide, density, pH, sulphates, etc. —
to predict `alcohol`. Data are split 70/30 into train/test sets and modelled
with linear regression, ridge regression, and random forest.

Best result (random forest, held-out test set):

- R² ≈ 0.915, RMSE ≈ 0.357
- MAE ≈ 0.248, MAPE ≈ 2.3%

Both linear models reached R² ≈ 0.842 / RMSE ≈ 0.452, showing the non-linear
ensemble captured relationships the linear models missed.

## Notebooks

- `02_regression.ipynb` — template regression walkthrough (PyCaret 4.0).
- `ai_report.ipynb` — graded report: load white-wine data → fit
  `RegressionExperiment(target="alcohol")` → compare `lr` / `ridge` / `rf`
  → predict on test set → save model to `artifacts/`.

## Dataset

UCI Wine Quality (ID 186), fetched at runtime with `ucimlrepo`:

```python
from ucimlrepo import fetch_ucirepo
wine_quality = fetch_ucirepo(id=186)
```

No CSV is committed; running a notebook downloads the data.

## Setup

Requires Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
jupyter lab
```

Run `ai_report.ipynb` top to bottom. The fitted random forest is saved to:

- `artifacts/whitewine_alcohol_rf.pkl`
- `artifacts/whitewine_alcohol.pkl`

## Project structure

```text
.
├── 02_regression.ipynb
├── ai_report.ipynb
├── artifacts/
│   ├── whitewine_alcohol.pkl
│   └── whitewine_alcohol_rf.pkl
├── requirements.txt
├── LICENSE
└── README.md
```

## License

MIT — see [LICENSE](LICENSE).
