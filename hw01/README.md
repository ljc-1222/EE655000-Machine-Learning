HW1 - Wine Classification with MAP Detector
===========================================

Overview
--------
This homework implements a Gaussian Naive Bayes style MAP (Maximum A Posteriori)
classifier for the Wine dataset in `Wine.csv`.

The script:
1. Reads the dataset.
2. Creates `train.csv` and `test.csv` if they do not already exist.
   - Test set: randomly samples 20 examples from each class.
   - Train set: all remaining examples.
3. Estimates class prior, per-feature mean, and variance from the training set.
4. Classifies each test sample using MAP decision rule in log-space.
5. Prints test accuracy.
6. Visualizes test data in 2D using PCA.
7. Displays a confusion matrix.

Files
-----
- `HW1.py`: main homework script.
- `Wine.csv`: source dataset.
- `train.csv`: generated training split (first run only, unless deleted).
- `test.csv`: generated test split (first run only, unless deleted).

Dependencies
------------
Install Python 3.10+ and these packages:
- numpy
- pandas
- matplotlib
- scikit-learn

How to Run
----------
From the `hw01` directory:
`python HW1.py`

Expected Output
---------------
- Console output:
  - `MAP detector accuracy: XX.XX%`
- Two figures:
  1. PCA scatter plot of test samples
  2. Confusion matrix

Notes
-----
- The train/test split is random and not fixed by a seed, so results can vary.
- If `train.csv` and `test.csv` already exist, the script reuses them.
- To regenerate a new split, delete both files and run the script again.
