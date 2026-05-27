import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Set seed
SEED = 42
rng = np.random.default_rng(SEED)

# Data loading
base_dir = os.path.dirname(__file__)
exercise = pd.read_csv(os.path.join(base_dir, "exercise.csv"))
calories = pd.read_csv(os.path.join(base_dir, "calories.csv"))
data = exercise.merge(calories, on = "User_ID")

# Basic preprocessing
data["Gender"] = data["Gender"].map({"male": 1.0, "female": 0.0})
y = data["Calories"].to_numpy(dtype = float)
x = data.drop(columns = ["User_ID", "Calories"]).to_numpy(dtype = float)

# Shuffle and split data into 70:10:20
idx = rng.permutation(len(y))
x, y = x[idx], y[idx]

n_train = int(0.7 * len(y))
n_valid = int(0.1 * len(y))

x_train, y_train = x[:n_train], y[:n_train]
x_valid, y_valid = x[n_train:n_train + n_valid], y[n_train:n_train + n_valid]
x_test,  y_test  = x[n_train + n_valid:], y[n_train + n_valid:]

# Degree-2 basis expansion, still linear in weights
def expand_degree2(x):
    feat = [x, x ** 2]
    for i in range(x.shape[1]):
        for j in range(i + 1, x.shape[1]):
            feat.append((x[:, i] * x[:, j]).reshape(-1, 1))
    return np.hstack(feat)

x_train = expand_degree2(x_train)
x_valid = expand_degree2(x_valid)
x_test  = expand_degree2(x_test)

# Standardization using training statistics
mean = x_train.mean(axis = 0)
std = x_train.std(axis = 0)
std[std == 0] = 1.0

x_train = (x_train - mean) / std
x_valid = (x_valid - mean) / std
x_test  = (x_test  - mean) / std

# Add bias term
x_train = np.hstack([np.ones((x_train.shape[0], 1)), x_train])
x_valid = np.hstack([np.ones((x_valid.shape[0], 1)), x_valid])
x_test  = np.hstack([np.ones((x_test.shape[0], 1)),  x_test])

# Required function: Maximum Likelihood Regression / Ordinary Least Squares
def MLR(x_train, y_train, x_pred):
    w_ml = np.linalg.pinv(x_train) @ y_train
    return x_pred @ w_ml, w_ml

# Required function: Bayesian Linear Regression
def BLR(x_train, y_train, x_pred):
    w_ols = np.linalg.pinv(x_train) @ y_train
    residual = y_train - x_train @ w_ols
    beta = 1.0 / max(np.mean(residual ** 2), 1e-12)
    alpha = 1e-6

    s_inv = alpha * np.eye(x_train.shape[1]) + beta * (x_train.T @ x_train)
    s = np.linalg.pinv(s_inv)
    m = beta * s @ x_train.T @ y_train
    return x_pred @ m, m, s

# Evaluation
y_test_pred, w_ml = MLR(x_train, y_train, x_test)
y_valid_pred, m_blr, s_blr = BLR(x_train, y_train, x_valid)

mlr_mse = np.mean((y_test - y_test_pred) ** 2)
blr_mse = np.mean((y_valid - y_valid_pred) ** 2)

print(f"MLR Testing MSE: {mlr_mse:.6f}")
print(f"BLR Validation MSE: {blr_mse:.6f}")


# Sweep the amount of training data used by BLR
ratios = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00]
blr_nums = []
blr_mses = []

for ratio in ratios:
    num = max(1, int(ratio * len(x_train)))
    y_valid_pred, m_blr, s_blr = BLR(x_train[:num], y_train[:num], x_valid)
    mse = np.mean((y_valid - y_valid_pred) ** 2)
    blr_nums.append(num)
    blr_mses.append(mse)
    print(f"BLR using {num:5d} training samples ({100 * ratio:5.1f}%): Validation MSE = {mse:.6f}")

plt.figure(figsize = (8, 6))
plt.plot(blr_nums, blr_mses, marker = "o")
plt.xlabel("Number of training samples used in BLR")
plt.ylabel("Validation MSE")
plt.title("BLR Validation MSE with Different Numbers of Observations")
plt.grid(True)
plt.tight_layout()
plt.savefig("blr_mse_sweep.png", dpi = 200)
plt.show(block = False)

# Plot the best-fit lines
feature_names = [col for col in data.drop(columns = ["User_ID", "Calories"]).columns]
raw_x = data.drop(columns = ["User_ID", "Calories"]).to_numpy(dtype = float)
raw_y = data["Calories"].to_numpy(dtype = float)
raw_x, raw_y = raw_x[idx], raw_y[idx]

duration_col = feature_names.index("Duration")
duration_train = raw_x[:n_train, duration_col]
calories_train = raw_y[:n_train]

num_obs = 100
x_obs = duration_train[:num_obs]
y_obs = calories_train[:num_obs]

x_mean = x_obs.mean()
x_std = x_obs.std()
if x_std == 0:
    x_std = 1.0

x_obs_std = ((x_obs - x_mean) / x_std).reshape(-1, 1)
x_obs_std = np.hstack([np.ones((x_obs_std.shape[0], 1)), x_obs_std])

x_grid = np.linspace(x_obs.min(), x_obs.max(), 200)
x_grid_std = ((x_grid - x_mean) / x_std).reshape(-1, 1)
x_grid_std = np.hstack([np.ones((x_grid_std.shape[0], 1)), x_grid_std])

y_grid_mlr, w_mlr_plot = MLR(x_obs_std, y_obs, x_grid_std)
y_grid_blr, m_blr_plot, s_blr_plot = BLR(x_obs_std, y_obs, x_grid_std)

rng_plot = np.random.default_rng(SEED)
w_samples = rng_plot.multivariate_normal(m_blr_plot, s_blr_plot, size = 12)

plt.figure(figsize = (8, 6))
plt.scatter(x_obs, y_obs, color = "blue", label = "Observations")

for i, w_sample in enumerate(w_samples):
    y_sample = x_grid_std @ w_sample
    if i == 0:
        plt.plot(x_grid, y_sample, color = "red", alpha = 0.35, label = "Bayesian Posterior Fits")
    else:
        plt.plot(x_grid, y_sample, color = "red", alpha = 0.35)

plt.plot(x_grid, y_grid_mlr, "k--", linewidth = 2, label = "OLS Fit")
plt.xlabel("Duration (min)")
plt.ylabel("Calories")
plt.title("Posterior Predictions with Limited Observations")
plt.legend()
plt.tight_layout()
plt.savefig("posterior_predictions_limited_observations.png", dpi = 200)
plt.show()