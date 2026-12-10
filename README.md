# NBA Shooting Scalability Prediction

**Applied machine learning | Sports analytics | Python**

Can young NBA players maintain league-average three-point shooting efficiency when their shooting responsibilities increase? This undergraduate applied machine learning project explores that question using historical player-season observations and a reliability-adjusted shooting feature.

## Key result

The strongest observed configuration was a Random Forest augmented with an empirical-Bayes shooting feature: **69.5% mean balanced accuracy** across five player-disjoint outer test folds, compared with **64.8%** for a basketball-specific baseline. The improvement is promising rather than conclusive.

![Model comparison](figures/model_comparison.png)

*Error bars represent standard deviations across the five outer folds, not confidence intervals.*

## Research design

- **Cohort:** 209 season-pair observations from 157 unique players (121 successes, 88 failures).
- **Eligibility:** age 25 or younger, at least 100 three-point attempts and 500 minutes in both seasons, and an increase of at least one three-point attempt per 36 minutes in the following season.
- **Outcome:** whether next-season three-point percentage meets or exceeds that season's league average, conditional on the increase in shooting responsibility.
- **Features:** nine prior-season predictors covering age, experience, minutes, shooting volume, role and efficiency. Future-season variables are excluded from model inputs.
- **Models:** Logistic Regression, Random Forest and RBF Support Vector Machine, compared with a majority-class baseline and a basketball-specific prior-season shooting rule.
- **Validation:** five outer and three inner stratified, player-grouped folds; hyperparameter tuning uses balanced accuracy, with preprocessing fitted on training data only.

## Methodological contribution: empirical Bayes

A shooting percentage calculated from a small number of attempts is less reliable than the same percentage calculated from many attempts. The project uses a Beta prior centred on the season's league-average three-point percentage to shrink noisy estimates toward that average. A custom scikit-learn transformer estimates prior strength inside each training fold and supplies the adjusted league-relative shooting percentage as an additional feature.

A control experiment compares this feature with simply adding total three-point attempts to the original nine predictors.

![Random Forest feature control](figures/random_forest_control.png)

## Results

| Configuration | Balanced accuracy (mean ± fold SD) | ROC-AUC (mean) |
|---|---:|---:|
| Basketball baseline | 64.8% ± 8.1 pp | 0.694 |
| Logistic Regression (raw) | 66.8% ± 8.2 pp | 0.710 |
| Random Forest (raw) | 65.9% ± 5.3 pp | 0.728 |
| RBF SVM (raw) | 65.5% ± 3.0 pp | 0.721 |
| Logistic Regression (EB) | 67.0% ± 10.1 pp | 0.703 |
| **Random Forest (EB)** | **69.5% ± 5.9 pp** | **0.731** |
| RBF SVM (EB) | 66.1% ± 5.2 pp | 0.715 |

The best observed model also achieved mean MCC of 0.392, average precision of 0.802 and Brier score of 0.209. The empirical-Bayes Random Forest exceeded the basketball rule in all five outer folds. A 2,000-resample player-cluster bootstrap gave a descriptive 95% interval of approximately −1.5 to +11.2 percentage points for the balanced-accuracy difference against the basketball rule; the interval includes zero.

## Limitations

- The dataset is small and was examined repeatedly during development; cross-validation is not an independent external holdout.
- The model estimates efficiency conditional on increased shooting responsibility, not whether a player will receive more attempts.
- Season-level data omit shot context such as defender distance and shot type.
- The results are predictive, not causal; more data and independent validation are needed.

## Technologies

Python, pandas, NumPy, SciPy, scikit-learn, Matplotlib and Jupyter Notebook.

## Repository scope

This repository is a portfolio overview of an undergraduate academic project. Full source notebooks, assignment materials and player-level data are not included in this showcase while publication and data redistribution permissions are being clarified. The figures and metrics are from the project's recorded final experiment, not a new validation run.
