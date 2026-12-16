# Next-Season-Fantasy-Points-Prediction
# Predicting Next-Season Fantasy Points for WRs, RBs, and TEs

Using a player's statistics from the prior NFL season, can we predict their PPR fantasy points next season better than simply predicting last season's total?

## Data

- **Source:** [nflverse](https://github.com/nflverse) player stats, loaded with `nflreadpy` (regular season, 2016 to 2025)
- **Players:** WR, RB, and TE with at least 8 games played in the prior season
- **Features:** 27 numeric prior-season stats (receiving, rushing, targets, EPA, shares, and so on) plus last season's PPR points
- **Target:** next season's PPR fantasy points

## Approach

- **Time-based split by target season:** train 2017 to 2022 (1,667 player-seasons), validation 2023 to 2024 (589), test 2025 (300). The test season is used once, at the end.
- **Baselines:** repeat last season's PPR total, and the training-set mean
- **Models:** OLS (one feature and all features), ridge, lasso, polynomial regression (single feature and all features), ridge with position dummies and position interactions, a position-specific cubic, and KNN
- **Tuning:** time-ordered cross-validation (each fold trains only on earlier seasons) for ridge, lasso, and polynomial models, with the 1-SE rule where relevant
- **Uncertainty:** 95% bootstrap confidence intervals on the test RMSE and on the improvement over the baseline

## Results

Validation RMSE (lower is better):

| Model | Validation RMSE |
|---|---|
| Cubic regression on last season's points | **60.22** |
| Ridge (all features) | 60.65 |
| KNN (k = 25) | 60.84 |
| OLS (all features) | 61.22 |
| Baseline: repeat last season's points | 65.35 |

The selected model is a **cubic regression using only last season's PPR points**. On the held-out 2025 season:

| | Test RMSE |
|---|---|
| Selected model | **58.00** (95% CI 52.37 to 63.44) |
| Repeat last season's total | 62.99 |
| Training mean | 86.01 |

The improvement over repeating last season's total is **4.99 points** (95% CI 1.25 to 8.47).

**Takeaway:** last season's fantasy points carry nearly all of the usable signal. Adding more stats, regularization, polynomial terms, or position-specific effects did not meaningfully beat a slightly curved, shrunk version of last year's total. A typical prediction is still off by about 58 points, so this is useful as a baseline, not as a precise forecast.

## Limitations

- One chronological split and a single test season (300 players), so another season could rank the models differently
- Time-ordered cross-validation used only three folds, so the chosen hyperparameters are noisy
- The features do not capture injuries, role changes, or team context
- Survivorship bias: only players who also played the following season are included
- `wopr` is exactly `1.5 * target_share + 0.7 * air_yards_share`, so those three features are perfectly collinear and their OLS coefficients should not be interpreted individually
- nflverse data is revised over time, so rerunning on a fresh download may give slightly different numbers

## Run it

```bash
pip install numpy pandas matplotlib seaborn scikit-learn nflreadpy pyarrow
jupyter notebook predicting_fpts.ipynb
```

## Files

- `predicting_fpts.ipynb`: full analysis (data prep, features, baselines, models, comparison, test evaluation)

## Author

Anvit Watwani, UCLA (Statistics and Data Science)
