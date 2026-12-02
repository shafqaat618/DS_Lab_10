import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score,
    f1_score, roc_auc_score
)

# 1. Read the dataset
df = pd.read_csv("bank.csv", sep=";")

# 2. Select the input columns required by Task 2
numeric = ["balance", "campaign"]
categorical = ["education", "marital"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 3. Use the same 80/20 stratified split as Task 1
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. Preprocessing pipeline
preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])

def evaluate_tree(depth):
    """Train and evaluate one Decision Tree with the requested depth."""
    model = Pipeline([
        ("prepare", preprocessing),
        ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))
    ])

    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    probability = model.predict_proba(X_test)[:, 1]

    return {
        "depth": depth,
        "matrix": confusion_matrix(y_test, predicted),
        "precision": precision_score(y_test, predicted, zero_division=0),
        "recall": recall_score(y_test, predicted, zero_division=0),
        "f1": f1_score(y_test, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probability)
    }

# 5. Train and evaluate both requested tree depths
results = [evaluate_tree(4), evaluate_tree(8)]

lines = [
    "TASK 2: DECISION TREE CLIENT CLASSIFIER",
    "=" * 44,
    f"Dataset rows: {len(df)}",
    f"Train/test rows: {len(X_train)} / {len(X_test)}",
    "Numeric columns: balance, campaign",
    "Categorical columns: education, marital",
    ""
]

for result in results:
    lines.extend([
        f"DECISION TREE - MAX DEPTH {result['depth']}",
        "-" * 35,
        "Confusion matrix (rows = actual, columns = predicted):",
        str(result["matrix"]),
        f"Precision: {result['precision']:.3f}",
        f"Recall:    {result['recall']:.3f}",
        f"F1-score:  {result['f1']:.3f}",
        f"ROC-AUC:  {result['roc_auc']:.3f}",
        ""
    ])

# 6. Comparison table
lines.extend([
    "COMPARISON",
    "Depth | F1-score | ROC-AUC",
    "------|----------|--------"
])
for result in results:
    lines.append(
        f"{result['depth']:>5} | {result['f1']:.3f}    | {result['roc_auc']:.3f}"
    )

best = max(results, key=lambda item: item["f1"])
lines.extend([
    "",
    f"Test F1 comparison: Depth {best['depth']} has the better test F1-score "
    f"({best['f1']:.3f})."
])

output = "\n".join(lines)
print(output)

with open("task2_results.txt", "w", encoding="utf-8") as file:
    file.write(output + "\n")

print("\nResults saved to task2_results.txt")
