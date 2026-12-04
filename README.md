# EV Purchase Prediction (Kaggle Playground S6E9)

Predicting whether a customer will buy an electric vehicle from demographic, commuting, and charging-access features, for Kaggle's [Playground Series, Season 6 Episode 9](https://www.kaggle.com/competitions/playground-series-s6e9).

## Results

| Model | 5-fold CV ROC AUC | Public leaderboard |
|---|---|---|
| Logistic regression (baseline) | 0.93809 | 0.93738 |
| LightGBM | 0.94116 | 0.94102 |
| XGBoost | 0.94122 | **0.94111** |
| XGBoost + engineered features | 0.94123 | 0.94077 |

The gradient-boosted models beat the logistic-regression baseline by about 0.003 AUC. My engineered features slightly improved the cross-validation score but not the leaderboard score, so the plain XGBoost model was the best submission.

## Approach

- **EDA:** no missing values or duplicates; train and test distributions are nearly identical; environmental concern and annual income have the strongest correlation with the target.
- **Preprocessing:** a scikit-learn pipeline with scaling and one-hot encoding.
- **Models:** 5-fold cross-validated ROC AUC for logistic regression, random forest, MLP, LightGBM, and XGBoost.
- **Feature engineering:** a custom scikit-learn transformer that adds derived features (the "fe v1" row).

## Run it

```bash
pip install -r requirements.txt
# add KAGGLE_API_KEY to a .env file, then:
jupyter notebook ev_purchase_prediction.ipynb
```

Python · pandas · scikit-learn · LightGBM · XGBoost · seaborn
