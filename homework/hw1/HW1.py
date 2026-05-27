import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Read the CSV data from the file.
data = pd.read_csv(os.path.join(os.path.dirname(__file__), 'Wine.csv'))
type = sorted(data[data.columns[0]].unique())
feat = [col for col in data.columns if col != data.columns[0]] 

# Check if train.csv and test.csv exist.
if not os.path.exists('train.csv') or not os.path.exists('test.csv'):

    # Randomly select 20 instances of each type as test data
    test_data_list = []
    
    for c in type:
        inst = data[data['target'] == c].sample(n = 20)
        test_data_list.append(inst)
        
    # Combine the test data
    test_data = pd.concat(test_data_list)

    # Save the test data to a CSV file
    test_data.to_csv('test.csv', index = False)

    # Save the remaining data as training data
    train_data = data.drop(test_data.index)
    train_data.to_csv('train.csv', index = False)

# Load the training and test data
train_data = pd.read_csv('train.csv')
test_data  = pd.read_csv('test.csv')

# Derive the likelihood and prior for each type
type_prior = {}
type_mean = {}
type_variance = {}

for t in type:
    type_subset = train_data[train_data[train_data.columns[0]] == t][feat].to_numpy()
    type_prior[t] = len(type_subset) / len(train_data)
    type_mean[t] = type_subset.mean(axis = 0)
    type_variance[t] = type_subset.var(axis = 0)
    
# Get the testing data and ground truth
x_test = test_data[feat].to_numpy()
y_test = test_data[test_data.columns[0]].to_numpy()

# Get the predict result
y_pred = []

for x in x_test:
    prob = {}
    
    for t in type:
        mean = type_mean[t]
        variance = type_variance[t]
        log_likelihood = -0.5 * (np.log(2 * np.pi * variance) + ((x - mean) ** 2) / variance).sum()
        log_prior = np.log(type_prior[t])
        prob[t] = log_likelihood + log_prior
        
    y_pred.append(max(prob, key = prob.get))

# Derive and print the accurcy 
y_pred = np.array(y_pred)
acc = (y_pred == y_test).mean()
print(f"MAP detector accuracy: {100 * acc:.2f}%")

# PCA visualiztion for test data
scaler = StandardScaler()
x_train_std = scaler.fit_transform(train_data[feat].to_numpy()) 
x_test_std = scaler.transform(x_test)                           

pca = PCA(n_components = 2)
pca.fit(x_train_std)                 
x_test_pca = pca.transform(x_test_std) 

plt.figure()
for t in type:
    idx = (y_test == t)
    plt.scatter(
        x_test_pca[idx, 0],
        x_test_pca[idx, 1],
        label = f"wine {t}")

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA Visualization of Test Data")
plt.legend()
plt.show(block = False)

# Build and display the comfusion matrix
cm = confusion_matrix(y_test, y_pred)
display = ConfusionMatrixDisplay(confusion_matrix = cm,
                                 display_labels = [f"wine {t}" for t in type])

display.plot(cmap = "Blues")
plt.title("Confusion Matrix")
plt.show()

