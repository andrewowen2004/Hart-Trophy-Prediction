# Hart Trophy Prediction

**Andrew Owen** – CSCI-B455, Fall 2026

Predicts the NHL Hart Trophy (MVP) winner from player and team stats, 1990–2026,
and tests whether voters reward individual stats or team success.

## Folders

- `code/` – Python scripts
- `data/raw/` – hand-made traded-player fixes
- `data/processed/` – scraped and cleaned data
- `figures/` – charts used in the report
- `report.pdf` – the report

## How to run

```
pip install -r requirements.txt
python code/merge.py
python code/clean.py
python code/model.py
python code/analysis.py
```

Run the commands from the main project folder. The data is already included,
so the scrapers (`web_scraper.py`, `standings_scraper.py`) do not need to be run.

## What you get

- `model.py` prints how many test-season winners (2020–2026) each method got right:
  most points 3/7, ridge 3/7, random forest 4/7
- `analysis.py` prints the feature-group results and saves the charts to `figures/`

## Data

Hart voting and NHL standings from Hockey-Reference: https://www.hockey-reference.com