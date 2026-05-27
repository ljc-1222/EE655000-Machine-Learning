import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Set seed
SEED = 42

# Data loading
root_path  = Path("Data")
test_path  = root_path / "Data_test"
train_path = root_path / "Data_train"

x_test, y_test = [], []

for file_path in sorted(test_path.rglob("*.png")):
    
    with Image.open(file_path) as img:
        
        x_test.append(img.copy())
        y_test.append(file_path.parent.name)

x, y = [], []
x_train, y_train = [], []
x_valid, y_valid = [], []

for file_path in train_path.rglob("*.png"):
    with Image.open(file_path) as img:
        x.append(img.copy())
        y.append(file_path.parent.name)

x_train, x_valid, y_train, y_valid = train_test_split(
    x,
    y,
    test_size = 0.2,
    stratify = y,
    random_state = SEED,
)

# Dimension reduction by PCA
scaler = StandardScaler()
pca = PCA(n_components = 2, random_state = SEED)

x_train = np.array(x_train).reshape(len(x_train), -1)
x_train = scaler.fit_transform(x_train)
x_train = pca.fit_transform(x_train)

x_valid = np.array(x_valid).reshape(len(x_valid), -1)
x_valid = scaler.transform(x_valid)
x_valid = pca.transform(x_valid)

x_test = np.array(x_test).reshape(len(x_test), -1)
x_test = scaler.transform(x_test)
x_test = pca.transform(x_test)

classes = np.unique(np.array(y_train))
fig, ax = plt.subplots(figsize = (8, 6))

for cls in classes:
    mask = (np.array(y_train) == cls)
    ax.scatter(x_train[mask, 0], x_train[mask, 1], label = cls)
    
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.legend()
plt.show(block = False)

# One-hot encoding
label_map = {cls: i for i, cls in enumerate(classes)}

def one_hot(labels):
    
    encoded = np.zeros((len(labels), 3))
    
    for i, label in enumerate(labels):
        encoded[i, label_map[label]] = 1.0  
        
    return encoded

y_test  = one_hot(y_test)
y_train = one_hot(y_train)
y_valid = one_hot(y_valid)

# Add bias
def add_bias(x):
    return np.hstack([x, np.ones((x.shape[0], 1))])

x_test  = add_bias(x_test)
x_train = add_bias(x_train)
x_valid = add_bias(x_valid)

# Class for neural network
class NeuralNetwork:
    
    def __init__(
        self,
        layer_sizes = [3, 5, 3],
        lr = 5e-3,
        seed = SEED
    ):
        self.lr = lr
        self.num_layers = len(layer_sizes) - 1
        
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, np.sqrt(2.0 / m), (m, n))
                  for m, n in zip(layer_sizes[:-1], layer_sizes[1:])]
        self.b = [np.zeros((1, n)) for n in layer_sizes[1:]]
        self.z = []
        self.a = []
        
        # States for Adam optimizer
        self.m_w = [np.zeros_like(W) for W in self.W]
        self.v_w = [np.zeros_like(W) for W in self.W]
        self.m_b = [np.zeros_like(b) for b in self.b]
        self.v_b = [np.zeros_like(b) for b in self.b]
        self.t = 0
        
    def forward(self, x):
        
        self.a = [x]
        self.z = []
        a = x
        
        for i in range(self.num_layers):
            
            z = a @ self.W[i] + self.b[i]
            self.z.append(z)
            
            if i < self.num_layers - 1:
                a = np.maximum(0, z)
            
            else:
                e = np.exp(z - z.max(axis = 1, keepdims = True))
                a = e / e.sum(axis = 1, keepdims = True)
                
            self.a.append(a)
        
        return a
    
    def backward(self, y, optimizer = "sgd", beta1 = 0.9, beta2 = 0.999, eps = 1e-8):
        
        N = y.shape[0]
        dz = (self.a[-1] - y) / N
        
        if optimizer == "adam":
            self.t += 1
        
        for i in range(self.num_layers - 1, -1, -1):
            
            W_old = self.W[i].copy()
            dW = self.a[i].T @ dz
            db = dz.sum(axis = 0, keepdims = True)
            
            if optimizer == "adam":
                self.m_w[i] = beta1 * self.m_w[i] + (1 - beta1) * dW
                self.v_w[i] = beta2 * self.v_w[i] + (1 - beta2) * (dW ** 2)
                self.m_b[i] = beta1 * self.m_b[i] + (1 - beta1) * db
                self.v_b[i] = beta2 * self.v_b[i] + (1 - beta2) * (db ** 2)
                
                m_w_hat = self.m_w[i] / (1 - beta1 ** self.t)
                v_w_hat = self.v_w[i] / (1 - beta2 ** self.t)
                m_b_hat = self.m_b[i] / (1 - beta1 ** self.t)
                v_b_hat = self.v_b[i] / (1 - beta2 ** self.t)
                
                self.W[i] -= self.lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
                self.b[i] -= self.lr * m_b_hat / (np.sqrt(v_b_hat) + eps)
            
            else:
                self.W[i] -= self.lr * dW
                self.b[i] -= self.lr * db
            
            if i > 0:
                dz = (dz @ W_old.T) * (self.z[i - 1] > 0)
 
class Optimizer:
    
    def __init__(self, lr):
        self.lr = lr
        
    def SGD_step(self, model):
        pass
                
    def momentum_step(self, model, beta):
        pass
    
    def Adam_step(self, model, beta1, beta2):
        pass
    
    
# Functions for training the model
def cross_entropy(y_pred, y_true):
    return -np.mean(np.sum(y_true * np.log(np.clip(y_pred, 1e-12, None)), axis = 1))

def accuracy(y_pred, y_true):
    return float(np.mean(np.argmax(y_pred, axis = 1) == np.argmax(y_true, axis = 1)))

def decision_regions(model, x_data, grid_size = 250, margin = 0.5):
    
    x_2d = x_data[:, :2]
    x_min, x_max = x_2d[:, 0].min() - margin, x_2d[:, 0].max() + margin
    y_min, y_max = x_2d[:, 1].min() - margin, x_2d[:, 1].max() + margin
    
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, grid_size),
        np.linspace(y_min, y_max, grid_size),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    grid_with_bias = add_bias(grid)
    grid_pred = model.forward(grid_with_bias)
    zz = np.argmax(grid_pred, axis = 1).reshape(xx.shape)
    
    return xx, yy, zz

def plot_decision_regions(model, x_data, y_data, class_names, title):
    
    xx, yy, zz = decision_regions(model, x_data)
    y_idx = np.argmax(y_data, axis = 1)
    
    fig, ax = plt.subplots(figsize = (8, 6))
    ax.contourf(xx, yy, zz, alpha = 0.25, levels = np.arange(len(class_names) + 1) - 0.5, cmap = "viridis")
    
    for i, cls in enumerate(class_names):
        mask = (y_idx == i)
        ax.scatter(x_data[mask, 0], x_data[mask, 1], label = cls, s = 20)
    
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.show(block = False)

def train(model: NeuralNetwork, 
          x_train: np.ndarray, 
          y_train: np.ndarray, 
          x_valid: np.ndarray, 
          y_valid: np.ndarray, 
          epochs: int = 100, 
          batch_size: int = 32,
          optimizer: str = "sgd"):
    
    train_loss, valid_acc, valid_loss = [], [], []
    N = x_train.shape[0]
    
    for epoch in range(epochs):
        
        rng = np.random.default_rng(SEED)
        idx = rng.permutation(N)    
        x_shuf, y_shuf = x_train[idx], y_train[idx]
        
        epoch_loss, n_batches = 0.0, 0
        
        for i in range(0, N, batch_size):
            
            x_batch, y_batch = x_shuf[i : i + batch_size], y_shuf[i : i + batch_size]
            y_pred = model.forward(x_batch)
            epoch_loss += cross_entropy(y_pred, y_batch)
            n_batches += 1
            model.backward(y_batch, optimizer = optimizer)
            
        train_loss.append(epoch_loss / n_batches)
        
        y_pred = model.forward(x_valid)
        valid_loss.append(cross_entropy(y_pred, y_valid))
        valid_acc.append(accuracy(y_pred, y_valid))

    return train_loss, valid_loss, valid_acc

# Train the two-layer model
two_layer_model = NeuralNetwork(layer_sizes = [3, 8, 3], lr = 3.5e-3)
train_loss_2layer, valid_loss_2layer, valid_acc_2layer = train(two_layer_model, x_train, y_train, x_valid, y_valid, 
                                          epochs = 225, batch_size = 16, optimizer = "sgd")

plot_decision_regions(two_layer_model, x_train, y_train, classes, "Decision Regions of two-layer model (Train Data)")
plot_decision_regions(two_layer_model, x_test, y_test, classes, "Decision Regions of two-layer model (Test Data)")

# Plot the training and validation loss and accuracy for the two-layer model
fig, ax = plt.subplots(1, 2, figsize = (12, 6)) # left: loss curve, right: accuracy curve
ax[0].set_title("Loss Curve")
ax[0].plot(train_loss_2layer, label = "Train Loss")
ax[0].plot(valid_loss_2layer, label = "Valid Loss")
ax[0].set_xlabel("Epoch")
ax[0].set_ylabel("Loss")
ax[0].legend()
ax[1].set_title("Accuracy Curve")
ax[1].plot(valid_acc_2layer, label = "Valid Accuracy")
ax[1].set_ylim(0.4, 1)
ax[1].set_xlabel("Epoch")
ax[1].set_ylabel("Accuracy")
ax[1].legend()
fig.suptitle("Two-layer Model")
plt.show(block = False)
plt.tight_layout()

# Train the three-layer model
three_layer_model = NeuralNetwork(layer_sizes = [3, 8, 3, 3], lr = 1.5e-3)
train_loss_3layer, valid_loss_3layer, valid_acc_3layer = train(three_layer_model, x_train, y_train, x_valid, y_valid, 
                                          epochs = 425, batch_size = 16, optimizer = "sgd")

plot_decision_regions(three_layer_model, x_train, y_train, classes, "Decision Regions of three-layer model (Train Data)")
plot_decision_regions(three_layer_model, x_test, y_test, classes, "Decision Regions of three-layer model (Test Data)")

# Plot the training and validation loss for the three-layer model
fig, ax = plt.subplots(1, 2, figsize = (12, 6)) # left: loss curve, right: accuracy curve
ax[0].set_title("Loss Curve")
ax[0].plot(train_loss_3layer, label = "Train Loss")
ax[0].plot(valid_loss_3layer, label = "Valid Loss")
ax[0].set_xlabel("Epoch")
ax[0].set_ylabel("Loss")
ax[0].legend()
ax[1].set_title("Accuracy Curve")
ax[1].plot(valid_acc_3layer, label = "Valid Accuracy")
ax[1].set_ylim(0.4, 1)
ax[1].set_xlabel("Epoch")
ax[1].set_ylabel("Accuracy")
ax[1].legend()
fig.suptitle("Three-layer Model")
plt.show()
plt.tight_layout()

# Test the models
print(f"Using the 2-layer model with train loss {train_loss_2layer[-1]:.4f}, valid loss {valid_loss_2layer[-1]:.4f}, valid accuracy {valid_acc_2layer[-1]:.4f}")
test_acc = accuracy(two_layer_model.forward(x_test), y_test)
print(f"Test Accuracy for 2-layer model: {test_acc:.4f}")

print(f"Using the 3-layer model with train loss {train_loss_3layer[-1]:.4f}, valid loss {valid_loss_3layer[-1]:.4f}, valid accuracy {valid_acc_3layer[-1]:.4f}")
test_acc = accuracy(three_layer_model.forward(x_test), y_test)
print(f"Test Accuracy for 3-layer model: {test_acc:.4f}")