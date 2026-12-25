# Thai League 1 Match Prediction Model

A Dixon-Coles Poisson model that predicts scorelines, win/draw/loss probabilities and expected goals for Thai League 1 matches. It records every prediction before kickoff and scores it against the actual result and the betting market's odds.

## What it does

- Predicts the exact scoreline, the win/draw/loss probabilities and the expected goals for each team.
- Uses time-decay weighting, so recent matches count more, and an xG-based likelihood for the 2025-26 season.
- Generates a 10,000-run Monte Carlo simulation and a scoreline heatmap for any fixture.
- Keeps a live record of predictions for the 2026-27 season, with an HTML accuracy dashboard.

## Results

**Backtest (2025-26 season, trained on 2021-22 to 2024-25 only):**

| Metric | Result |
|---|---|
| Outcome accuracy (win/draw/loss) | 51.7% |
| Always-home-win baseline | 43.3% |
| Exact scoreline accuracy | 17.1% |

Limitation: the draw threshold was tuned on the same season used for the test, so the 51.7% figure is optimistic. A fairer test would tune on one season and evaluate on another.

**Live tracking (2026-27 season):** see `prediction_tracker.json` and the dashboard for current figures. In the early gameweeks the betting market has been more accurate than the model. These results are reported as they are.

## Project structure

| File | Purpose |
|---|---|
| `dixon_coles.py` | The model: fitting, prediction and scoreline grids |
| `gameweek.py` | Weekly pipeline: predict, record results, score, and rebuild the dashboard |
| `simulate.py` | Monte Carlo simulation and heatmap generator |
| `predict.py` | Command-line predictions and team ratings |
| `tpl_matches_combined.csv` | Master match database, 2021-22 to 2026-27 |
| `prediction_tracker.json` | Scored prediction record for the live season |
| `backtest_results.csv` | Match-by-match backtest output |
| `fixtures_gwN.csv`, `results_gwN.csv` | Weekly inputs for 2026-27, from GW5 onward |

## How to run

Install the packages:

```
pip install numpy pandas scipy
```

Predict a gameweek before kickoff:

```
python gameweek.py predict --gw 14 --fixtures fixtures_gw14.csv
```

Record results after the matches:

```
python gameweek.py results --gw 14 --results results_gw14.csv
```

Each command writes an HTML report you can open in a browser.

## Data

Match results for 2021-22 to 2025-26 were collected from public league results and checked against official season tables. The 2026-27 results were entered each week, with xG and betting odds taken from FotMob and 1xBET. Team names are normalised across sources.

## What I'd improve next

- Tune the draw threshold on one season and test it on another.
- Automate data collection so results don't need to be entered by hand.
- Add a database in place of CSV and JSON files.

## Licence

Add a licence here if you want others to reuse the code, for example MIT.
