import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(
    "https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/data/heart-disease.csv"
)
df = df.dropna()

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ]),
    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=7)),
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, random_state=42
    ),
}

for name, model in models.items():
  model.fit(X_train, y_train)
  preds = model.predict(X_test)
  print(f"=== {name} ===")
  print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
  print(confusion_matrix(y_test, preds))
  print(classification_report(y_test, preds))

best_model = models["Random Forest"]
sample_patient = X_test.iloc[[0]]
prediction = best_model.predict(sample_patient)
probabilities = best_model.predict_proba(sample_patient)
print("Sample Prediction:", int(prediction[0]))
print("Class Probabilities:", probabilities[0])
