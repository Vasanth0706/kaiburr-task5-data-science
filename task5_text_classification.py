import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib

# ==============================
# 1. Load dataset
# ==============================
print("Loading dataset...")
# Download CSV from https://catalog.data.gov/dataset/consumer-complaint-database
# For demo, assume file is saved as "consumer_complaints.csv"
df = pd.read_csv("consumer_complaints.csv", low_memory=False)

# Some datasets have different column names - adjust as needed
text_col = "Consumer complaint narrative"
product_col = "Product"
df = df[[product_col, text_col]].dropna()

# ==============================
# 2. Filter & map categories
# ==============================
print("Filtering categories...")
df["product_lower"] = df[product_col].str.lower()

def map_label(prod: str):
    if "credit reporting" in prod: return 0
    if "debt collection" in prod: return 1
    if "consumer loan" in prod: return 2
    if "mortgage" in prod: return 3
    return None

df["label"] = df["product_lower"].apply(map_label)
df = df.dropna(subset=["label"])

# ==============================
# 3. Text preprocessing
# ==============================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["clean_text"] = df[text_col].apply(clean_text)

print("Dataset size:", df.shape)

# ==============================
# 4. Train/test split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["label"], test_size=0.2, random_state=42
)

# ==============================
# 5. Models
# ==============================
pipelines = {
    "logreg": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1,2))),
        ("clf", LogisticRegression(max_iter=1000))
    ]),
    "rf": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000)),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=42))
    ])
}

# ==============================
# 6. Train & evaluate
# ==============================
best_model = None
best_score = 0

for name, pipe in pipelines.items():
    print(f"\nTraining {name}...")
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    report = classification_report(y_test, preds, zero_division=0)
    print(report)
    acc = np.mean(preds == y_test)
    if acc > best_score:
        best_score = acc
        best_model = pipe

print(f"\nBest model accuracy: {best_score:.4f}")

# ==============================
# 7. Save model
# ==============================
joblib.dump(best_model, "best_text_classifier.joblib")
print("Best model saved as best_text_classifier.joblib")

# ==============================
# 8. Prediction demo
# ==============================
sample_text = [
    "My credit report has incorrect information",
    "The debt collector is harassing me for money",
    "I am unable to pay my consumer loan on time",
    "I want to refinance my mortgage but facing issues"
]
preds = best_model.predict(sample_text)
print("\nSample predictions:")
for txt, label in zip(sample_text, preds):
    print(f"{txt} => Class {label}")
