import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score, precision_recall_fscore_support, confusion_matrix
from matplotlib import pyplot as plt
import seaborn as ns

def initialize_parameters(layer_sizes):
    weights = []
    biases = []

    for i in range(len(layer_sizes) - 1):
        n_in = layer_sizes[i]
        n_out = layer_sizes[i + 1]

        # small random weights to start (Xavier or small Gaussian)
        w = np.random.randn(n_in, n_out) * np.sqrt(2/n_in)
        b = np.zeros((1, n_out))

        weights.append(w)
        biases.append(b)

    return weights, biases


def relu(z):
    return np.maximum(z, 0)


def relu_derivative(z):
    return (z > 0).astype(float)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def sigmoid_derivative(a):
    return a * (1 - a)


def forward_propagation(X, weights, biases, activations):
    a = X
    caches = [(None, a)]

    for i in range(len(weights)):
        z = np.dot(a, weights[i]) + biases[i]

        if activations[i] == 'relu':
            a = relu(z)
        elif activations[i] == 'sigmoid':
            a = sigmoid(z)
        else:
            a = z  # Linear activation if not specified

        caches.append((z, a))

    X_hat = a  # Final output reconstruction
    return caches, X_hat


def backward_propagation(X, X_hat, weights, biases, caches, activations, lr = 0.001):
    m = X.shape[0]
    L = len(weights)

    dA = (X_hat - X)  # derivative of loss w.r.t. output
    for i in reversed(range(L)):
        z_curr, a_curr = caches[i + 1]
        z_prev, a_prev = caches[i]

        if activations[i] == 'relu':
            dZ = dA * relu_derivative(z_curr)
        elif activations[i] == 'sigmoid':
            dZ = dA * sigmoid_derivative(a_curr)
        else:
            dZ = dA  # derivative = 1

        dW = np.dot(a_prev.T, dZ) / m
        db = np.sum(dZ, axis=0, keepdims=True) / m

        weights[i] -= lr * dW
        biases[i] -= lr * db

        dA = np.dot(dZ, weights[i].T)

    loss = np.mean((X_hat - X) ** 2)
    return loss

def training_process(X, weights, biases, activations, epochs, batch_size, lr):

    m = X.shape[0]

    for epoch in range(epochs):

        permutation = np.random.permutation(m)
        X_shuffled = X[permutation]

        for i in range(0, m, batch_size):
            X_batch = X_shuffled[i: i + batch_size]

            caches, X_hat = forward_propagation(X_batch, weights, biases, activations)
            loss = backward_propagation(X_batch, X_hat, weights, biases, caches, activations, lr)

        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {loss}")

    return weights, biases, caches


# Architecture definition
layer_sizes = [29, 16, 8, 4, 8, 16, 29]  # Encoder + Decoder
activations = ['relu', 'relu', 'relu', 'relu', 'relu', 'sigmoid']

weights, biases = initialize_parameters(layer_sizes)  # this can be relocated in code
df = pd.read_csv('C:/Users/brkyy/Desktop/coding/python/datamining/datasets/unsupervised_ann_training.csv')

df = df.drop(columns=['Time', 'Class'], errors='ignore')

scaler = MinMaxScaler()
X = scaler.fit_transform(df.values)

# we'll start from 1 epoch for testing purposes
# and increase number of epochs gradually and optimize
weights, biases, caches = training_process(X, weights, biases, activations, 30, 256, 0.001)

y_pred = caches[-1][1]  # final output

df_test = pd.read_csv("C:/Users/brkyy/Desktop/coding/python/datamining/datasets/unsupervised_ann_test.csv")

y_test_true = df_test['Class'].values

df_test = df_test.drop(columns=['Time', 'Class'], errors='ignore')

X_test = scaler.transform(df_test.values)

_, X_test_hat = forward_propagation(X_test, weights, biases, activations)
test_errors = np.mean((X_test - X_test_hat)**2, axis=1)

# Calculate threshold first
threshold = np.percentile(test_errors, 95)
y_test_pred = (test_errors > threshold).astype(int)

# Plot Confusion Matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test_true, y_test_pred)
ns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Normal', 'Fraud'],
            yticklabels=['Normal', 'Fraud'])
plt.title(f'Confusion Matrix\n(Threshold={threshold:.5f})')
plt.ylabel('Actual Class')
plt.xlabel('Predicted Class')
plt.tight_layout()
plt.show()

print("\n" + "Classification Metrics:")
print(classification_report(y_test_true, y_test_pred))

roc_auc = roc_auc_score(y_test_true, test_errors)
pr_auc = average_precision_score(y_test_true, test_errors)

print("ROC-AUC:", round(roc_auc, 4))
print("PR-AUC:", round(pr_auc, 4))
print("Threshold:", round(threshold, 5))

print("\nMost Important 5 Attributes:")
feature_names = df.columns.tolist()  # Get the actual feature names
feature_importance = np.abs(weights[0]) # Importance based on first layer weights
important_indices = np.argsort(np.sum(feature_importance, axis=1))[-5:][::-1]
for idx in important_indices:
    importance_value = np.sum(feature_importance[idx])
    print(f"{feature_names[idx]}: Importance = {importance_value:.4f}")
