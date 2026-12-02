import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score,
    f1_score, roc_auc_score
)

# 1. Read the UCI Bank Marketing dataset
df = pd.read_csv("bank.csv", sep=";")

# 2. Select the input columns required by Task 1
numeric = ["age", "balance"]
categorical = ["job", "housing"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 3. Split into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. Preprocess numeric and categorical columns
preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])

# 5. Build and train the KNN pipeline
knn = Pipeline([
    ("prepare", preprocessing),
    ("model", KNeighborsClassifier(n_neighbors=3))
])
knn.fit(X_train, y_train)

# 6. Predict and calculate evaluation metrics
predicted = knn.predict(X_test)
probability = knn.predict_proba(X_test)[:, 1]

cm = confusion_matrix(y_test, predicted)
precision = precision_score(y_test, predicted, zero_division=0)
recall = recall_score(y_test, predicted, zero_division=0)
f1 = f1_score(y_test, predicted, zero_division=0)
roc_auc = roc_auc_score(y_test, probability)

# 7. Prepare output and save it to task1_results.txt
lines = [
    "TASK 1: KNN SUBSCRIPTION CLASSIFIER",
    "=" * 42,
    f"Dataset rows: {len(df)}",
    f"Train/test rows: {len(X_train)} / {len(X_test)}",
    "Selected numeric columns: age, balance",
    "Selected categorical columns: job, housing",
    "KNN neighbors: 3",
    "",
    "Confusion matrix (rows = actual, columns = predicted):",
    str(cm),
    f"Precision: {precision:.3f}",
    f"Recall:    {recall:.3f}",
    f"F1-score:  {f1:.3f}",
    f"ROC-AUC:  {roc_auc:.3f}",
    "",
    "False Positive (FP): The model predicts that a customer will subscribe",
    "when the customer actually does not subscribe.",
    "False Negative (FN): The model predicts that a customer will not subscribe",
    "when the customer actually subscribes."
]
result = "\n".join(lines)
print(result)

with open("task1_results.txt", "w", encoding="utf-8") as file:
    file.write(result + "\n")

print("\nResults saved to task1_results.txt")
