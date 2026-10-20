# Fashion Recommendation System

An AI-powered fashion recommendation project using product metadata, association rules, hybrid ranking, and outfit recommendations.

## Requirements

- Python 3.12 recommended
- Git
- VS Code with Python and Jupyter extensions

## Setup on Windows

Run these commands from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If Python 3.12 is unavailable, install it or use another supported Python version.

## Tests

```powershell
python -m pytest -q
```

## Outfit recommendations

```powershell
python ml/recommend_outfits.py --article-id 0351484002 --top-k 10
```

Use an article ID present in the processed H&M catalogue.

## Jupyter notebook

Open notebooks/Fashion_Recommendation_Viva.ipynb in VS Code and select the project's .venv kernel.

```powershell
python -m jupyter lab notebooks/Fashion_Recommendation_Viva.ipynb
```

The notebook uses shared project modules. Training and evaluation cells may take longer when enabled.

## Optional Fashion Product Images dataset

Keep large datasets outside Git. Configure alternate dataset paths with:

```powershell
$env:FASHION_DATA_DIR = "C:\path\to\fashion\raw"
$env:FASHION_CLEAN_OUTPUT = "C:\path\to\fashion\processed\styles_clean.csv"
```

Never commit credentials, .env files, private datasets, or large raw image collections.

## API

```powershell
python -m uvicorn backend.app.main:app --reload
```

API documentation: http://127.0.0.1:8000/docs

## Data notes

- H&M catalogue and transactions are separate from Fashion Product Images.
- Do not join product IDs across datasets without a verified mapping.
- Customer-date baskets are proxies when actual order IDs are unavailable.
- Offline recommendation metrics do not independently measure outfit aesthetics or user satisfaction.

## Git checks

```powershell
git status --short
git diff --check
git diff --cached --check
```
