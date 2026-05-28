HW2 - Image Classification with PCA and Neural Networks
=======================================================

Overview
--------
This homework implements a neural-network-based image classification pipeline
using PCA-reduced features from image data.

The script:
1. Loads PNG images from `Data/Data_train` and `Data/Data_test`.
2. Splits training data into train/validation sets with stratification.
3. Flattens image pixels, standardizes features, and reduces dimensions to 2D with PCA.
4. Visualizes the PCA projection of training samples.
5. One-hot encodes labels and adds a bias term to input features.
6. Trains two models:
   - 2-layer network (`[3, 8, 3]`)
   - 3-layer network (`[3, 8, 3, 3]`)
7. Plots decision regions, loss curves, and validation accuracy.
8. Prints final train/validation statistics and test accuracy for both models.

Files
-----
- `HW2.py`: main homework script.
- `Data/Data_train/`: training images organized by class folders.
- `Data/Data_test/`: test images organized by class folders.

Dependencies
------------
Install Python 3.10+ and these packages:
- numpy
- matplotlib
- pillow
- scikit-learn

How to Run
----------
From the `hw02` directory:
`python HW2.py`

Expected Output
---------------
- Console output:
  - Final train loss, validation loss, validation accuracy for each model
  - `Test Accuracy for 2-layer model: X.XXXX`
  - `Test Accuracy for 3-layer model: X.XXXX`
- Multiple figures:
  1. PCA scatter plot of training samples
  2. Decision region plots (train/test) for 2-layer model
  3. Decision region plots (train/test) for 3-layer model
  4. Loss/accuracy curves for each model

Notes
-----
- The train/validation split is controlled by `SEED = 42` for reproducibility.
- PCA is set to 2 components mainly for visualization and low-dimensional decision plots.
- The script currently assumes 3 classes in one-hot encoding.
