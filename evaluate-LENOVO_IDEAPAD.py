import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_curve, roc_curve, auc, precision_score, recall_score, f1_score, accuracy_score
from prettytable import PrettyTable  # Import PrettyTable for table display

# Load model
model = keras.models.load_model("best_model_vgg19_lstm.h5")

# Load test dataset
from dataset import load_datasets
_, _, test_ds = load_datasets()

# Extract true labels and predictions
y_true = []
y_pred_prob = []

for images, labels in test_ds:
    y_true.extend(labels.numpy())  # Extract true labels
    y_pred_prob.extend(model.predict(images).flatten())  # Get predicted probabilities

# Convert lists to numpy arrays
y_true = np.array(y_true)
y_pred_prob = np.array(y_pred_prob)
y_pred = (y_pred_prob > 0.5).astype("int")  # Convert probabilities to binary predictions

# Compute confusion matrix
cm = confusion_matrix(y_true, y_pred)

# Plot confusion matrix
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()

# Compute metrics
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
accuracy = accuracy_score(y_true, y_pred)

# Display metrics in a table
table = PrettyTable()
table.field_names = ["Metric", "Value"]
table.add_row(["Precision", f"{precision:.4f}"])
table.add_row(["Recall", f"{recall:.4f}"])
table.add_row(["F1 Score", f"{f1:.4f}"])
table.add_row(["Accuracy", f"{accuracy:.4f}"])
print("\nPerformance Metrics:")
print(table)

# Classification Report
print("\nClassification Report:\n", classification_report(y_true, y_pred))

# Plot Precision-Recall Curve
precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_pred_prob)
plt.figure(figsize=(6, 5))
plt.plot(recall_vals, precision_vals, marker='.', label="Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.grid()
plt.show()

# Plot ROC Curve
fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color='blue', label=f"ROC Curve (AUC = {roc_auc:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid()
plt.show()
