print("\nMost Important 10 Attributes:")
feature_names = df.columns.tolist()  # Get the actual feature names
feature_importance = np.abs(weights[0]) # Importance based on first layer weights
important_indices = np.argsort(np.sum(feature_importance, axis=1))[-10:][::-1]
for idx in important_indices:
    importance_value = np.sum(feature_importance[idx])
    print(f"{feature_names[idx]}: Importance = {importance_value:.4f}")
