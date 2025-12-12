import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score

df = pd.read_csv('../data/diabetes_risk.csv')

print("# === Dataset Information ===")
print("Shape:", df.shape)
print("\nColumn dtypes and non-null counts:")
print(df.info())

print("\nClass distribution (diabetes_risk):")
print(df['diabetes_risk'].value_counts().to_dict())

# Prepare features and labels
X = df[['glucose_level', 'bmi', 'age']].values.astype(float)
y = df['diabetes_risk'].values.astype(int)

# Split into 75% train, 25% test (random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

print("\n# === Data Split ===")
print("Train shapes:", X_train.shape, y_train.shape)
print("Test shapes :", X_test.shape, y_test.shape)


def sigmoid(z):
    """Sigmoid activation (vectorized)"""
    return 1.0 / (1.0 + np.exp(-z))

def binary_cross_entropy(y_true, y_prob, eps=1e-15):
    """Compute mean binary cross-entropy (log loss)."""
    y_prob = np.clip(y_prob, eps, 1 - eps)
    loss = - (y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob))
    return np.mean(loss)

def compute_gradients(X, y_true, y_prob):
    """
    Compute gradients of the loss w.r.t weights and bias.
    X: (n_samples, n_features)
    y_true: (n_samples,)
    y_prob: (n_samples,)
    returns: dw (n_features,1), db (scalar)
    """
    n = X.shape[0]
    error = (y_prob - y_true).reshape(-1, 1)  # (n,1)
    dw = (X.T @ error) / n                    # (n_features, 1)
    db = np.sum(error) / n
    return dw, db


n_features = X_train.shape[1]
weights = np.zeros((n_features, 1))  # shape (3,1)
bias = 0.0

learning_rate = 0.01
epochs = 100

loss_history = []
y_train_f = y_train.astype(float)

for epoch in range(1, epochs + 1):
    # Forward
    logits = X_train @ weights + bias        # (n,1)
    probs = sigmoid(logits).reshape(-1)      # (n,)
    # Loss
    loss = binary_cross_entropy(y_train_f, probs)
    loss_history.append(loss)
    # Gradients
    dw, db = compute_gradients(X_train, y_train_f, probs)
    # Update
    weights = weights - learning_rate * dw
    bias = bias - learning_rate * db
    if epoch % 20 == 0 or epoch == 1 or epoch == epochs:
        print(f"Epoch {epoch:3d}/{epochs:3d} - Loss: {loss:.6f}")

print("\n# === Training Complete ===")
print("Initialization:")
print("Weights shape:", weights.shape)
print("Bias:", 0.0)
print("Learning rate:", learning_rate)
print("Epochs:", epochs)

print("\nFinal Weights:")
print(np.round(weights, 4))
print("Final Bias:")
print(round(float(bias), 4))
print("Final Loss:", round(loss_history[-1], 6))

logits_test = X_test @ weights + bias
probs_test = sigmoid(logits_test).reshape(-1)

def get_metrics_at_threshold(probs, y_true, threshold):
    preds = (probs >= threshold).astype(int)
    accuracy = np.mean(preds == y_true)
    precision = precision_score(y_true, preds, zero_division=0)
    recall = recall_score(y_true, preds, zero_division=0)
    return accuracy, precision, recall

thresholds = [0.3, 0.5, 0.7]
rows = []
for thr in thresholds:
    acc, prec, rec = get_metrics_at_threshold(probs_test, y_test, thr)
    rows.append({'Threshold': thr, 'Accuracy': acc, 'Precision': prec, 'Recall': rec})

results_df = pd.DataFrame(rows)
results_df['F1'] = 2 * (results_df['Precision'] * results_df['Recall']) / (
    results_df['Precision'] + results_df['Recall'] + 1e-15
)

print("\n# === Threshold Analysis ===")
print(results_df[['Threshold', 'Accuracy', 'Precision', 'Recall']].to_string(index=False))

# Recommend best threshold by F1
best_row = results_df.loc[results_df['F1'].idxmax()]
recommended_threshold = float(best_row['Threshold'])
print("\nRecommended Threshold:", recommended_threshold)
print(
    "Justification: This threshold yields the highest F1 score "
    f"({best_row['F1']:.4f}), balancing precision ({best_row['Precision']:.4f}) and recall ({best_row['Recall']:.4f})."
)

plt.figure(figsize=(8, 5))
plt.plot(range(1, epochs + 1), loss_history)
plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("Training Loss Curve")
plt.grid(True)
plt.show()

print("\n# === OUTPUTS (Compact Summary) ===\n")
print("Dataset Information:")
print(f"Shape: {df.shape}")
print(f"Class distribution: {df['diabetes_risk'].value_counts().to_dict()}")

print("\nData Split:")
print(f"Train shapes: {X_train.shape}, {y_train.shape}")
print(f"Test shapes:  {X_test.shape}, {y_test.shape}")

print("\nInitialization:")
print(f"Weights shape: {weights.shape}")
print("Bias: 0")
print(f"Learning rate: {learning_rate}")
print(f"Epochs: {epochs}")

print("\nTraining Complete:")
print("Final Weights:", np.array2string(np.round(weights, 4), separator=', '))
print("Final Bias:", round(float(bias), 4))
print("Final Loss:", round(loss_history[-1], 6))

print("\nThreshold Analysis:")
print(results_df[['Threshold', 'Accuracy', 'Precision', 'Recall']].to_string(index=False))

print("\nRecommended Threshold:", recommended_threshold)
print("Justification:",
      f"Highest F1 score = {best_row['F1']:.4f}; balances precision and recall as shown above.")
