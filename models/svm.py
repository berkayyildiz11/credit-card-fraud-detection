import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score, matthews_corrcoef, precision_score, 
                             recall_score, f1_score, roc_auc_score, average_precision_score)
from matplotlib import pyplot as plt
import seaborn as ns

class SVM:
    def __init__(self, learning_rate=0.001, lambda_param=0.01, C=1.0, epochs=1000):
        self.learning_rate = learning_rate
        self.lambda_param = lambda_param
        self.C = C
        self.epochs = epochs
        self.w = None
        self.b = None

    def fit(self, X, y):
        # 1. Label handling: Ensure labels are -1 and 1
        y = np.where(y <= 0, -1, 1)

        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0
        
        indices = np.arange(n_samples)

        for epoch in range(self.epochs):
            # 2. Shuffling (Critical)
            np.random.shuffle(indices)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            if epoch % 100 == 0:
                print(f"Epoch {epoch}/{self.epochs}")

            for k in range(n_samples):
                x_i = X_shuffled[k]
                y_i = y_shuffled[k]

                # Margin condition
                condition = y_i * (np.dot(x_i, self.w) + self.b) >= 1

                # 3. Update Weights
                if condition:
                    self.w -= self.learning_rate * (2 * self.lambda_param * self.w)
                else:
                    self.w -= self.learning_rate * (2 * self.lambda_param * self.w - self.C * y_i * x_i)
                    self.b -= self.learning_rate * (-self.C * y_i)

        print("Training completed.")

    # NEW: Returns raw scores (needed for AUC metrics)
    def decision_function(self, X):
        return np.dot(X, self.w) + self.b

    def predict(self, X):
        scores = self.decision_function(X)
        return np.where(scores >= 0, 1, 0)

# --- Main Execution ---
if __name__ == "__main__":
    try:
        # Load Data
        df_training = pd.read_csv(r'C:/Users/brkyy/Desktop/coding/python/datamining/datasets/svm_training.csv')
        df_test = pd.read_csv(r'C:/Users/brkyy/Desktop/coding/python/datamining/datasets/svm_test.csv')

        X_train = df_training.drop(columns=['Class']).values
        y_train = df_training['Class'].values
        X_test = df_test.drop(columns=['Class']).values
        y_test = df_test['Class'].values

        # Scale Data
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Train Model
        print("Training SVM...")
        svm = SVM(learning_rate=0.001, lambda_param=0.01, C=1.0, epochs=1000)
        svm.fit(X_train_scaled, y_train)
        
        # Get Predictions
        y_pred = svm.predict(X_test_scaled)           # Returns 0 or 1
        y_scores = svm.decision_function(X_test_scaled) # Returns raw continuous scores

        # Visualiszation and Metrics

        # Plot Confusion Matrix
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_test, y_pred)
        ns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Normal', 'Fraud'],
            yticklabels=['Normal', 'Fraud'])
        plt.title(f'Confusion Matrix')
        plt.ylabel('Actual Class')
        plt.xlabel('Predicted Class')
        plt.tight_layout()
        plt.show()

        print("\n" + "Classification Metrics:")
        print(classification_report(y_test, y_pred))

        roc = roc_auc_score(y_test, y_scores)
        pr_auc = average_precision_score(y_test, y_scores)
        mcc = matthews_corrcoef(y_test, y_pred)

        print(f"\nROC-AUC: ", roc)
        print(f"PR-AUC: ", pr_auc)
        print("Matthews Correlation Coefficient (MCC): ", mcc)

        print("\nMost Important 5 Attributes:")
        feature_names = df_training.columns.tolist()  # Get the actual feature names
        feature_importance = np.abs(svm.w) # Importance based on first layer weights
        important_indices = np.argsort(np.abs(svm.w))[-5:][::-1]
        for idx in important_indices:
            importance_value = np.abs(svm.w[idx])
            print(f"{feature_names[idx]}: Importance = {importance_value:.4f}")


    except Exception as e:
        print(f"An error occurred: {e}")