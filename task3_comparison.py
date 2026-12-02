import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score,
    f1_score, roc_auc_score
)

# 1. Read the dataset
df = pd.read_csv("bank.csv", sep=";")

# 2. Select the columns required by Task 3
numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 3. Split into 60% training and 40% temporary data
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.40, random_state=42, stratify=y
)

# 4. Split the temporary data equally into 20% validation and 20% test
X_validation, X_test, y_validation, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

def make_preprocessing():
    """Create identical preprocessing steps for each candidate pipeline."""
    return ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])

# 5. Define the six candidate models
candidates = []

for neighbors in [3, 5, 9]:
    candidates.append((
        f"KNN (n_neighbors={neighbors})",
        Pipeline([
            ("prepare", make_preprocessing()),
            ("model", KNeighborsClassifier(n_neighbors=neighbors))
        ])
    ))

for depth in [3, 5, 8]:
    candidates.append((
        f"Decision Tree (max_depth={depth})",
        Pipeline([
            ("prepare", make_preprocessing()),
            ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))
        ])
    ))

# 6. Train candidates on training data and compare validation F1-scores
validation_results = []

for name, model in candidates:
    model.fit(X_train, y_train)
    validation_prediction = model.predict(X_validation)
    validation_f1 = f1_score(
        y_validation, validation_prediction, zero_division=0
    )
    validation_results.append((name, model, validation_f1))

# Select the model with the highest validation F1-score
best_name, best_model, best_validation_f1 = max(
    validation_results, key=lambda item: item[2]
)

# 7. Evaluate the selected model ONCE on the untouched test data
test_prediction = best_model.predict(X_test)
test_probability = best_model.predict_proba(X_test)[:, 1]

cm = confusion_matrix(y_test, test_prediction)
precision = precision_score(y_test, test_prediction, zero_division=0)
recall = recall_score(y_test, test_prediction, zero_division=0)
f1 = f1_score(y_test, test_prediction, zero_division=0)
roc_auc = roc_auc_score(y_test, test_probability)

# 8. Prepare the results file
lines = [
    "TASK 3: FAIR COMPARISON OF TWO CLASSIFIERS",
    "=" * 48,
    f"Dataset rows: {len(df)}",
    f"Training rows (60%): {len(X_train)}",
    f"Validation rows (20%): {len(X_validation)}",
    f"Test rows (20%): {len(X_test)}",
    "",
    "VALIDATION RESULTS FOR SIX CANDIDATE MODELS",
    "-" * 48,
    "Candidate model | Validation F1-score",
    "----------------|--------------------"
]

for name, model, score in validation_results:
    lines.append(f"{name} | {score:.3f}")

lines.extend([
    "",
    f"Selected classifier: {best_name}",
    f"Best validation F1-score: {best_validation_f1:.3f}",
    "",
    "FINAL TEST RESULTS (selected model only)",
    "-" * 42,
    "Confusion matrix (rows = actual, columns = predicted):",
    str(cm),
    f"Precision: {precision:.3f}",
    f"Recall:    {recall:.3f}",
    f"F1-score:  {f1:.3f}",
    f"ROC-AUC:  {roc_auc:.3f}",
    "",
    "Conclusion:",
    "False negatives are customers who actually subscribe but are predicted as",
    "non-subscribers. Recall measures how many actual subscribers the model finds.",
    "A higher recall means fewer actual subscribers are missed, which is important",
    "when the bank wants to identify as many potential subscribers as possible."
])

output = "\n".join(lines)
print(output)

with open("task3_results.txt", "w", encoding="utf-8") as file:
    file.write(output + "\n")

print("\nResults saved to task3_results.txt")
