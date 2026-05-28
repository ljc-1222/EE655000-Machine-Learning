HW3 - Linear Regression with MLR and BLR
========================================

Overview
--------
This homework implements linear regression for calorie prediction using
Maximum Likelihood Regression (MLR) and Bayesian Linear Regression (BLR).

The script:
1. Reads `exercise.csv` and `calories.csv`.
2. Merges both datasets by `User_ID`.
3. Encodes `Gender` as numeric values.
4. Shuffles the data with `SEED = 42`.
5. Splits the data into train/validation/test sets with a 70/10/20 ratio.
6. Expands input features to degree 2 using original features, squared
   features, and pairwise interaction terms.
7. Standardizes expanded features using training-set statistics.
8. Adds a bias term to the feature matrix.
9. Trains and evaluates MLR on the test set.
10. Trains and evaluates BLR on the validation set.
11. Sweeps different BLR training-sample ratios and plots validation MSE.
12. Visualizes posterior prediction lines using the `Duration` feature.

Files
-----
- `HW3.py`: main homework script.
- `exercise.csv`: exercise feature dataset.
- `calories.csv`: calorie target dataset.
- `blr_mse_sweep.png`: generated BLR validation-MSE sweep figure.
- `posterior_predictions_limited_observations.png`: generated posterior
  prediction figure.

Dependencies
------------
Install Python 3.10+ and these packages:
- numpy
- pandas
- matplotlib

How to Run
----------
From the `hw03` directory:
`python HW3.py`

Expected Output
---------------
- Console output:
  - `MLR Testing MSE: ...`
  - `BLR Validation MSE: ...`
  - BLR validation MSE for each training-sample ratio
- Two figures:
  1. BLR validation MSE sweep
  2. Posterior prediction lines with limited observations

Notes
-----
- The train/validation/test split is controlled by `SEED = 42` for
  reproducibility.
- `MLR` solves ordinary least squares with `numpy.linalg.pinv`.
- `BLR` estimates noise precision from the MLR residual MSE and uses
  `alpha = 1e-6` as a weak prior precision.
- The posterior prediction figure uses the first 100 training observations of
  the `Duration` feature and draws 12 posterior sample lines.
- The script reads CSV files relative to `HW3.py`, but generated PNG files are
  saved to the current working directory. Run from the `hw03` directory to keep
  the generated figures there.
